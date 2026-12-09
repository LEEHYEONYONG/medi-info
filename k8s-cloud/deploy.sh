#!/usr/bin/env bash
# 클라우드(hyeonyong-k3s) 배포 — WSL 의 이 저장소 폴더에서 실행
#   k8s-cloud/deploy.sh secrets   처음 한 번: 서버에 medi-secrets·ops-token·vapid-keys 를 만든다
#   k8s-cloud/deploy.sh           이미지 빌드 → ghcr.io 푸시 → ConfigMap → apply → 사전 적재
#
# 서버는 ssh hyeonyong-k3s (Cloudflare Access) 로 접속한다. 비밀값은 명령줄이 아니라 표준 입력으로 보낸다.
# 이미지 태그는 k8s-cloud/kustomization.yaml 의 newTag 하나로 정한다 (바꾸면 새 버전).
set -euo pipefail
cd "$(dirname "$0")/.."

SSH="ssh.exe -o BatchMode=yes hyeonyong-k3s"   # Windows 의 ssh (Cloudflare Access 설정이 Windows 쪽에 있음)
NS=medi-info
REG=ghcr.io/leehyeonyong
TAG=$(sed -n 's/.*newTag: "\([^"]*\)".*/\1/p' k8s-cloud/kustomization.yaml | head -1)
[ -n "$TAG" ] || { echo "kustomization.yaml 에서 newTag 를 못 찾음"; exit 1; }

remote() { $SSH "kubectl -n $NS $*"; }

if [ "${1:-}" = secrets ]; then
  # 로컬 .env 에서 공공데이터 키와 메일 계정만 가져가고, DB 비밀번호·JWT 키는 서버용으로 새로 만든다
  $SSH "kubectl create namespace $NS --dry-run=client -o yaml | kubectl apply -f -" >/dev/null
  if remote get secret medi-secrets >/dev/null 2>&1; then
    echo "medi-secrets 이미 있음 (바꾸려면 먼저 지우기: kubectl -n $NS delete secret medi-secrets)"
  else
    get() { sed -n "s/^$1=//p" .env | tr -d '\r' | head -1; }
    { echo "DB_USER=$(get DB_USER)"; echo "DB_NAME=$(get DB_NAME)"
      echo "DB_PASS=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
      echo "JWT_SECRET=$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
      echo "DATA_GO_KR_KEY=$(get DATA_GO_KR_KEY)"
      echo "SMTP_USER=$(get SMTP_USER)"; echo "SMTP_PASS=$(get SMTP_PASS)"
    } | $SSH "kubectl -n $NS create secret generic medi-secrets --from-env-file=/dev/stdin"
  fi
  remote get secret ops-token >/dev/null 2>&1 || \
    $SSH "kubectl -n $NS create secret generic ops-token --from-literal=token=\$(openssl rand -hex 32)"
  if ! remote get secret vapid-keys >/dev/null 2>&1; then
    # 웹 푸시 서명 키 (서버용으로 새로). 로컬과 다르면 로컬에서 구독한 브라우저는 다시 구독해야 하지만 서버는 새 DB 라 상관없음
    python3 - <<'PY' | $SSH "kubectl -n $NS create secret generic vapid-keys --from-env-file=/dev/stdin"
import base64
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()
k = ec.generate_private_key(ec.SECP256R1())
pub = k.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
print("VAPID_PRIVATE_KEY=" + b64(k.private_numbers().private_value.to_bytes(32, "big")))
print("VAPID_PUBLIC_KEY=" + b64(pub))
PY
  fi
  # 다른 앱과 같은 것은 codequest 네임스페이스에서 복사 (ghcr 읽기 토큰, R2 백업 키)
  for s in ghcr-pull r2-backup; do
    remote get secret $s >/dev/null 2>&1 || $SSH "kubectl -n codequest get secret $s -o json | python3 -c 'import json,sys; d=json.load(sys.stdin); d[\"metadata\"]={\"name\":\"$s\",\"namespace\":\"$NS\"}; print(json.dumps(d))' | kubectl apply -f -"
  done
  echo "--- $NS 의 Secret:"; remote get secret
  remote get secret bedrock >/dev/null 2>&1 || echo "⚠ bedrock Secret 이 아직 없음 → AI 질문·약봉지 읽기는 503 (나머지 기능은 동작)"
  exit 0
fi

echo "버전: $TAG"
for s in medi-secrets ops-token vapid-keys ghcr-pull r2-backup; do
  remote get secret $s >/dev/null 2>&1 || { echo "Secret $s 가 없음 → 먼저 k8s-cloud/deploy.sh secrets"; exit 1; }
done
remote get secret bedrock >/dev/null 2>&1 || echo "⚠ bedrock Secret 이 없음 → AI 질문·약봉지 읽기는 503 (나머지 기능은 동작)"

# 1) 이미지 (카카오 지도 키는 화면 코드에 들어가는 공개 키 — 카카오 개발자 콘솔에 medi.hyeonyong.com 도메인을 등록해야 지도가 뜸)
KAKAO=$(sed -n 's/^VITE_KAKAO_MAP_KEY=//p' frontend/.env.local 2>/dev/null | tr -d '\r' || true)
docker build -q -t $REG/medi-backend:$TAG backend >/dev/null
docker build -q -t $REG/medi-web:$TAG -f frontend/Dockerfile.prod --build-arg VITE_KAKAO_MAP_KEY="$KAKAO" frontend >/dev/null
docker build -q -t $REG/medi-ops:$TAG ops >/dev/null
gh auth token | docker login ghcr.io -u LEEHYEONYONG --password-stdin >/dev/null 2>&1
for n in backend web ops; do docker push -q $REG/medi-$n:$TAG; done
docker logout ghcr.io >/dev/null

# 2) 파일에서 만드는 ConfigMap (DB 처음 만들 때 SQL, 사전 적재 스크립트·데이터)
{
  kubectl -n $NS create configmap db-init --from-file=db/init --dry-run=client -o yaml; echo ---
  kubectl -n $NS create configmap dict-scripts --from-file=scripts/load_dict.py --from-file=scripts/load_synonym.py --dry-run=client -o yaml; echo ---
  kubectl -n $NS create configmap dict-data --from-file=data/dict --dry-run=client -o yaml
} | $SSH "kubectl apply -f -"

# 3) DB 가 이미 있으면 db/init 의 03번 이후 SQL 을 다시 적용 (팀 deploy.sh 와 같은 규칙: 모두 여러 번 실행해도 되는 SQL)
if remote get pod db-0 >/dev/null 2>&1; then
  remote wait --for=condition=ready pod/db-0 --timeout=120s >/dev/null
  for f in db/init/[0-9][0-9]_*.sql; do
    case "$(basename "$f")" in 0[0-2]_*) continue ;; esac
    $SSH "kubectl -n $NS exec -i db-0 -- sh -c 'psql -q -v ON_ERROR_STOP=1 -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\"'" < "$f"
  done
fi

# 4) 적용 + 사전 적재
RENDERED=$(kubectl kustomize k8s-cloud)
echo "$RENDERED" | $SSH "kubectl apply -f -"
# kubectl apply 는 파일에서 빠진 객체를 서버에 남겨 둔다 → limits.yaml 의 안전장치(이름표 hyeonyong.com/set=medi-limits)를
# 되돌리거나 지웠으면 서버에서도 지운다 (예: DB NetworkPolicy 만 남아 기다리기 없는 Job 이 실패하는 일 방지)
KEEP=$(echo "$RENDERED" | python3 -c '
import sys, yaml
for d in yaml.safe_load_all(sys.stdin):
    if d and (d["metadata"].get("labels") or {}).get("hyeonyong.com/set") == "medi-limits":
        group = d["apiVersion"].rpartition("/")[0]
        print(d["kind"].lower() + ("." + group if group else "") + "/" + d["metadata"]["name"])')
for o in $(remote get networkpolicy,ingressroute.traefik.io,middleware.traefik.io -l hyeonyong.com/set=medi-limits -o name); do
  grep -qxF "$o" <<<"$KEEP" || { echo "파일에서 빠진 안전장치 지움: $o"; remote delete "$o"; }
done
# set -e: ssh 는 마지막 명령의 결과만 돌려주므로, 앞에서 실패하면(예: 배포 시간 초과) 거기서 멈추고 실패를 돌려준다
$SSH "set -e
      kubectl -n $NS annotate deploy backend web ops kubernetes.io/change-cause=$TAG --overwrite >/dev/null
      for d in backend web ops push-worker; do kubectl -n $NS rollout status deploy/\$d --timeout=300s; done
      kubectl -n $NS delete job dict-load --ignore-not-found >/dev/null
      kubectl -n $NS create job dict-load --from=cronjob/dict-load
      kubectl -n $NS wait --for=condition=complete job/dict-load --timeout=180s"
echo "완료: https://medi.hyeonyong.com  (관리자: https://medi-admin.hyeonyong.com)"
