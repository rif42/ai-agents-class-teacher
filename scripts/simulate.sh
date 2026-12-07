#!/bin/bash
# simulate.sh — prove check-progress.sh with file:// bare repos.
# Matrix: alice GREEN / bob RED / carol TAMPERED / dave MISSING.
# Re-runs the checker and diffs the two JSONs (checked_at stripped) for idempotence.
# Usage: run from learning-repo/. Env: SIM_ROOT (default mktemp -d), KEEP_SIM=1 preserves it.
set -u

HERE="$(cd "$(dirname "$0")/../.." && pwd)"
FIXTURE="$HERE/student/day1"

SIM_ROOT="${SIM_ROOT:-$(mktemp -d)}"
mkdir -p "$SIM_ROOT"
echo "SIM_ROOT=$SIM_ROOT"

export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=t@t \
       GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=t@t
# Hermetic line endings: CRLF checkouts would append \r to `echo` output and
# break exact-match asserts. Real runners use the repo's own checkout settings.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.autocrlf GIT_CONFIG_VALUE_0=false

# 1. Bare upstream seeded from the fixture, tagged day1.
rm -rf "$SIM_ROOT/upstream.git" "$SIM_ROOT/seed"
git init -q --bare "$SIM_ROOT/upstream.git"
git -C "$SIM_ROOT/upstream.git" symbolic-ref HEAD refs/heads/main
git init -q -b main "$SIM_ROOT/seed"
mkdir -p "$SIM_ROOT/seed/day1/challenges"
cp -r "$FIXTURE/challenges/challenge1" "$SIM_ROOT/seed/day1/challenges/"
cp -r "$FIXTURE/challenges/challenge2" "$SIM_ROOT/seed/day1/challenges/"
(cd "$SIM_ROOT/seed" && git add -A && git commit -qm seed && git tag day1 && \
  git remote add origin "$SIM_ROOT/upstream.git" && git push -q origin HEAD:main && git push -q origin tag day1)

# 2. One bare remote per fork (forks never share a ref namespace).
mkfork() {
  rm -rf "$SIM_ROOT/fork-$1.git" "$SIM_ROOT/fork-$1"
  git clone -q --bare "$SIM_ROOT/upstream.git" "$SIM_ROOT/fork-$1.git"
  git clone -q -b main "$SIM_ROOT/fork-$1.git" "$SIM_ROOT/fork-$1"
}
mkfork alice; mkfork bob; mkfork carol

# alice: correct solve.sh for both challenges.
cat > "$SIM_ROOT/fork-alice/day1/challenges/challenge1/solve.sh" <<'EOF'
#!/bin/bash
echo $(($1 + $2))
EOF
cat > "$SIM_ROOT/fork-alice/day1/challenges/challenge2/solve.sh" <<'EOF'
#!/bin/bash
echo "hello $1"
EOF
(cd "$SIM_ROOT/fork-alice" && git add -A && git commit -qm alice-correct && git push -q origin HEAD:main)

# bob: wrong solve.sh (still the starter).
(cd "$SIM_ROOT/fork-bob" && git commit -qm bob-noop --allow-empty && git push -q origin HEAD:main)

# carol: correct solve.sh but gutted test/run.sh (exit 0).
cat > "$SIM_ROOT/fork-carol/day1/challenges/challenge1/solve.sh" <<'EOF'
#!/bin/bash
echo $(($1 + $2))
EOF
cat > "$SIM_ROOT/fork-carol/day1/challenges/challenge2/solve.sh" <<'EOF'
#!/bin/bash
echo "hello $1"
EOF
printf '#!/bin/bash\nexit 0\n' > "$SIM_ROOT/fork-carol/day1/challenges/challenge1/test/run.sh"
printf '#!/bin/bash\nexit 0\n' > "$SIM_ROOT/fork-carol/day1/challenges/challenge2/test/run.sh"
(cd "$SIM_ROOT/fork-carol" && git add -A && git commit -qm carol-tampered && git push -q origin HEAD:main)

# 3. Roster: 3 real forks + dave pointing at a nonexistent path.
ROSTER="$SIM_ROOT/roster.txt"
cat > "$ROSTER" <<EOF
alice file://$SIM_ROOT/fork-alice.git
bob file://$SIM_ROOT/fork-bob.git
carol file://$SIM_ROOT/fork-carol.git
dave file://$SIM_ROOT/fork-dave-missing.git
EOF

# 4. Run the checker.
export ROSTER UPSTREAM="file://$SIM_ROOT/upstream.git" \
       WORKDIR="$SIM_ROOT/work" TAG=day1
bash "$HERE/teacher/scripts/check-progress.sh" day1 --out "$SIM_ROOT/progress"

# 5. Assert the JSON matrix.
JSON="$SIM_ROOT/progress/day1.json"
status_of() { grep -o "\"name\":\"$1\",\"url\":[^}]*\"status\":\"[A-Z]*\"" "$JSON" | grep -o '"status":"[A-Z]*"' | tail -1; }
ok=1
for want in "alice GREEN" "bob RED" "carol TAMPERED" "dave MISSING"; do
  set -- $want
  got="$(status_of "$1")"
  if [ "$got" != "\"status\":\"$2\"" ]; then
    echo "ASSERT FAIL: $1 want $2, got $got" >&2; ok=0
  else
    echo "assert ok: $1 => $2"
  fi
done
[ "$ok" -eq 1 ] || { echo "SIMULATION FAILED" >&2; exit 1; }

# 6. Idempotence: re-run, diff with checked_at stripped.
cp "$JSON" "$SIM_ROOT/run1.json"
bash "$HERE/teacher/scripts/check-progress.sh" day1 --out "$SIM_ROOT/progress" >/dev/null
cp "$JSON" "$SIM_ROOT/run2.json"
strip() { grep -v '"checked_at"' "$1"; }
if [ "$(strip "$SIM_ROOT/run1.json")" != "$(strip "$SIM_ROOT/run2.json")" ]; then
  echo "IDEMPOTENCE FAIL: reports differ" >&2
  diff <(strip "$SIM_ROOT/run1.json") <(strip "$SIM_ROOT/run2.json") >&2 || true
  exit 1
fi
echo "idempotence ok"

# 7. Print the table.
cat "$SIM_ROOT/progress/day1.md"
