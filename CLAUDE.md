# Republic Clothes — video editing system

This repo is the brand's local, free editing system. When the user brings footage, a reference video or an
idea, use the `republic-video-editor` skill (`.claude/skills/republic-video-editor/SKILL.md`) — it defines the
whole workflow. Style skills: `rc-90s-commercial`, `rc-funny-viral`, `rc-premium-showcase`,
`rc-drop-announcement`, `rc-bts-thrift-story`, `rc-ai-lookbook`; reference analysis: `reference-style-analysis`.

- Entry point: `./rc` (python package `rcedit/`). Presets: `presets/*.yaml`. Brand: `brand/`.
- Projects live in `projects/<name>/` (gitignored media). Outputs in `projects/<name>/out/`.
- Always inspect rendered frames before delivering (contact sheets + extracted frames). Pixels and dB, not intentions.
- Never enable paid APIs or download unlicensed music/memes without the user's explicit authorisation.
- Product truth beats style: exact colours/logos/condition; every flaw shown and labelled.
- Dev checks: `python3 -m pytest -q tests` (fast unit tests), `./scripts/run_all_demos.sh` (full render of all six skills).
