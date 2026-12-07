#!/bin/bash
# check-progress.sh — poll student forks, run challenge tests, write progress report.
# Usage: check-progress.sh <day> [--out DIR]
# Env: ROSTER (default teacher/roster.txt), UPSTREAM (required),
#      WORKDIR (default teacher/.check-work), TAG (default = <day>).
# Exit 0 on a completed report (even when students are red);
# exit 2 only when upstream itself cannot be cloned.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEACHER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DAY="${1:-}"
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="${2:-}"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$DAY" ] || { echo "usage: check-progress.sh <day> [--out DIR]" >&2; exit 2; }

ROSTER="${ROSTER:-$TEACHER_DIR/roster.txt}"
UPSTREAM="${UPSTREAM:-}"
WORKDIR="${WORKDIR:-$TEACHER_DIR/.check-work}"
TAG="${TAG:-$DAY}"
OUT="${OUT:-$TEACHER_DIR/progress}"
[ -n "$UPSTREAM" ] || { echo "UPSTREAM is required" >&2; exit 2; }

mkdir -p "$WORKDIR" "$OUT"

# Clone upstream once; failure => exit 2.
rm -rf "$WORKDIR/upstream"
if ! git clone -q "$UPSTREAM" "$WORKDIR/upstream" 2>"$WORKDIR/upstream.err"; then
  echo "cannot clone upstream $UPSTREAM:" >&2
  cat "$WORKDIR/upstream.err" >&2
  exit 2
fi
if ! git -C "$WORKDIR/upstream" rev-parse -q --verify "$TAG^{commit}" >/dev/null; then
  echo "upstream has no ref $TAG" >&2
  exit 2
fi

# Challenge list from upstream at TAG.
CHALLENGES="$(git -C "$WORKDIR/upstream" -c core.quotePath=false ls-tree -d --name-only "$TAG" -- "$DAY/challenges/" 2>/dev/null | sed 's/.*\///')"

json_escape() {
  # Escape a single-line string for JSON double quotes.
  printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | tr -d '\r\n\t'
}

rank() { case "$1" in
  MISSING) echo 4 ;; TAMPERED) echo 3 ;; RED) echo 2 ;; GREEN) echo 1 ;; *) echo 0 ;;
esac; }

CHECKED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

md="$OUT/$DAY.md"
json="$OUT/$DAY.json"

# Markdown header.
{
  printf '# Progress — %s\n\n' "$DAY"
  printf 'Upstream `%s` @ `%s`, checked %s UTC.\n\n' "$UPSTREAM" "$TAG" "$CHECKED_AT"
  printf '| Student | SHA |'
  for c in $CHALLENGES; do printf ' %s |' "$c"; done
  printf ' Overall |\n|---|---|'
  for c in $CHALLENGES; do printf '%s' '---|'; done
  printf '%s\n' '---|'
} > "$md"

json_students=""
first_student=1

while IFS= read -r line || [ -n "$line" ]; do
  # Skip blanks and comments.
  case "$line" in ''|'#'*) continue ;; esac
  # shellcheck disable=SC2086
  set -- $line
  [ $# -ge 2 ] || continue
  name="$1"; url="$2"

  fdir="$WORKDIR/fork-$name"
  rm -rf "$fdir"
  sha=""; overall="GREEN"; overall_r=1
  ch_json=""; ch_md=""; first_ch=1

  if ! git clone -q --depth 1 "$url" "$fdir" 2>"$WORKDIR/clone-$name.err"; then
    sha=""
    overall="MISSING"
    detail="clone failed: $(head -c 200 "$WORKDIR/clone-$name.err" | tr '\n' ' ')"
    for c in $CHALLENGES; do
      [ "$first_ch" -eq 1 ] || ch_json="$ch_json,"
      first_ch=0
      ch_json="$ch_json{\"name\":\"$(json_escape "$c")\",\"status\":\"MISSING\",\"detail\":\"$(json_escape "$detail")\"}"
      ch_md="$ch_md | MISSING"
    done
  else
    sha="$(git -C "$fdir" rev-parse --short HEAD)"
    for c in $CHALLENGES; do
      cpath="$DAY/challenges/$c"
      tpath="$cpath/test"
      status=""; detail=""
      if ! git -C "$fdir" rev-parse -q --verify "HEAD:$cpath" >/dev/null; then
        status="MISSING"; detail="not in fork"
      else
        fork_test="$(git -C "$fdir" rev-parse "HEAD:$tpath" 2>/dev/null || echo none)"
        up_test="$(git -C "$WORKDIR/upstream" rev-parse "$TAG:$tpath" 2>/dev/null || echo none)"
        if [ "$fork_test" != "$up_test" ]; then
          status="TAMPERED"; detail="test/ differs from upstream@$TAG"
        else
          out_file="$WORKDIR/test-$name-$c.log"
          if command -v timeout >/dev/null 2>&1; then
            (cd "$fdir/$cpath" && timeout 120s bash test/run.sh >"$out_file" 2>&1)
          else
            (cd "$fdir/$cpath" && bash test/run.sh >"$out_file" 2>&1)
          fi
          code=$?
          if [ "$code" -eq 0 ]; then
            status="GREEN"; detail="pass"
          else
            status="RED"
            first_fail="$(grep -m1 '^FAIL' "$out_file" | head -c 200)"
            [ -n "$first_fail" ] || first_fail="$(tail -c 200 "$out_file" | tr '\n' ' ')"
            detail="exit $code: $first_fail"
          fi
        fi
      fi
      r="$(rank "$status")"
      [ "$r" -gt "$overall_r" ] && { overall="$status"; overall_r="$r"; }
      [ "$first_ch" -eq 1 ] || ch_json="$ch_json,"
      first_ch=0
      ch_json="$ch_json{\"name\":\"$(json_escape "$c")\",\"status\":\"$status\",\"detail\":\"$(json_escape "$detail")\"}"
      ch_md="$ch_md | $status"
    done
  fi

  [ -n "$sha" ] && md_sha="\`$sha\`" || md_sha="-"
  printf '| %s | %s%s | %s |\n' "$name" "$md_sha" "$ch_md" "$overall" >> "$md"

  [ "$first_student" -eq 1 ] || json_students="$json_students,"
  first_student=0
  if [ -n "$sha" ]; then sha_json="\"$sha\""; else sha_json="null"; fi
  json_students="$json_students{\"name\":\"$(json_escape "$name")\",\"url\":\"$(json_escape "$url")\",\"sha\":$sha_json,\"status\":\"$overall\",\"challenges\":[$ch_json]}"
done < "$ROSTER"

printf '{"day":"%s","checked_at":"%s","upstream":"%s","tag":"%s","students":[%s]}\n' \
  "$(json_escape "$DAY")" "$CHECKED_AT" "$(json_escape "$UPSTREAM")" "$(json_escape "$TAG")" \
  "$json_students" > "$json"

echo "wrote $md $json"
