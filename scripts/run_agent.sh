#!/usr/bin/env bash
# Install one coding agent and run it on a prompt: run_agent.sh claude|antigravity work|review PROMPT OUTPUT
# AGENT_KEY holds that agent's key. The answer goes to OUTPUT only, because the job log is public.
set -euo pipefail
agent=$1 mode=$2 prompt=$3 output=$4
[ -n "${AGENT_KEY:-}" ] || { echo "::error::No key is registered for $agent"; exit 1; }
key=$AGENT_KEY
unset AGENT_KEY

if [ "$agent" = claude ]; then
  npm install -g --silent @anthropic-ai/claude-code@2.1.358
  tools="Read,Glob,Grep"
  args=(--tools "$tools" --allowedTools "$tools")
  if [ "$mode" = work ]; then
    args=(--tools "$tools,Edit,Write,Bash" --permission-mode acceptEdits --allowedTools
      "$tools,Edit,Write,Bash(python3 -m unittest *),Bash(python3 scripts/security_audit_gate.py),Bash(git diff *),Bash(git status *)")
  fi
  # A subscription token and an API key go in different variables.
  case $key in sk-ant-api*) name=ANTHROPIC_API_KEY ;; *) name=CLAUDE_CODE_OAUTH_TOKEN ;; esac
  env "$name=$key" CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1 \
    claude -p --strict-mcp-config --setting-sources project "${args[@]}" < "$prompt" > "$output"
else
  # shortcut: the installer offers no pinned version, pin it when one is published.
  curl -fsSL https://antigravity.google/cli/install.sh | bash
  allow='[]' edit='""'
  if [ "$mode" = work ]; then
    edit='"accept-edits"'
    allow='["command(python3 -m unittest)","command(python3 scripts/security_audit_gate.py)","command(git diff)","command(git status)"]'
  fi
  mkdir -p ~/.gemini/antigravity-cli
  echo "{\"modelProvider\":\"gemini\",\"agentMode\":$edit,\"permissions\":{\"allow\":$allow}}" > ~/.gemini/antigravity-cli/settings.json
  GEMINI_API_KEY=$key AGY_CLI_DISABLE_AUTO_UPDATE=1 ~/.local/bin/agy -p "$(cat "$prompt")" > "$output"
fi
[ -s "$output" ] || { echo "::error::$agent returned nothing"; exit 1; }

# The change and the answer become public.
git add -A
if { git diff --cached --binary "$BASE_SHA"; cat "$output"; } | grep -F -- "$key" > /dev/null; then # not -q: it stops reading early, and pipefail would then hide a match
  rm -f "$output"
  echo "::error::The result contains the key. Nothing was kept."
  exit 1
fi
