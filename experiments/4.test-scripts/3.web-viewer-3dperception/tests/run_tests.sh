#!/usr/bin/env bash
# Runs the viewer-core tests (tests/core_tests.js) and prints one line per check.
# Runtime, in order of preference: node, gjs (GNOME JavaScript), headless Chromium / Chrome
# (tests/test_core.html with --dump-dom). Exit code: 0 all passed, 1 failures, 2 no runtime found.
#
# Command Breakdown (bare runtime path):
#   cat viewer-core.js core_tests.js runner.js > tmp.js  -> one script: library + tests + a small main
#   node tmp.js / gjs tmp.js                             -> run it; the main prints the lines and exits 1 on failure
# Command Breakdown (browser path):
#   "$BROWSER" --headless --disable-gpu --no-sandbox --dump-dom URL -> run the page and print its DOM
#   sed / grep                                                     -> keep the "ok" / "FAIL" / "RESULT" lines
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/runner.js" <<'EOF'
var out = (typeof console !== "undefined" && console.log) ? function (s) { console.log(s); } : print;
var res = runCoreTests(ViewerCore, runCoreTests.makeMockContext(), {});
out(res.lines.join("\n"));
out("RESULT: PASS " + res.pass + " FAIL " + res.fail);
var code = res.fail ? 1 : 0;
if (typeof process !== "undefined" && process.exit) { process.exit(code); }
else if (typeof imports !== "undefined" && imports.system) { imports.system.exit(code); }
EOF
cat "$DIR/../viewer-core.js" "$DIR/core_tests.js" "$TMP/runner.js" > "$TMP/all.js"

if command -v node >/dev/null 2>&1; then
  echo "runtime: node"; node "$TMP/all.js"; exit $?
fi
if command -v gjs >/dev/null 2>&1; then
  echo "runtime: gjs"; gjs "$TMP/all.js" 2> >(grep -v 'Gjs-Message\|Gjs-WARNING' >&2); exit $?
fi
for b in chromium-browser chromium google-chrome google-chrome-stable; do
  if command -v "$b" >/dev/null 2>&1; then
    DOM="$("$b" --headless --disable-gpu --no-sandbox --dump-dom "file://$DIR/test_core.html" 2>/dev/null)" || continue
    echo "runtime: $b (headless)"
    echo "$DOM" | sed -e 's/&gt;/>/g' -e 's/&lt;/</g' -e 's/&amp;/\&/g' | grep -E '^(ok  |FAIL|RESULT)|<pre id="out">' | sed 's/.*<pre id="out">//'
    echo "$DOM" | grep -qE 'RESULT: PASS [0-9]+ FAIL 0' && exit 0
    exit 1
  fi
done
echo "No JavaScript runtime found (node, gjs, Chromium/Chrome). Open tests/test_core.html in any browser instead." >&2
exit 2
