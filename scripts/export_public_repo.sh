#!/usr/bin/env bash
# Export a clean, lightweight (~10-12 MB) public open-source Git repository snapshot
# with all source code, WebGPU engine, harness, docs, MIT license, and clean scene manifests,
# while excluding private/personal folders (.agents, refs, internal logs/plans/reels) and heavy binary assets
# (hosted in Cloudflare R2 and fetched via `npm run fetch-assets`).
#
# Usage: bash scripts/export_public_repo.sh /path/to/open-scenes
set -euo pipefail

DEST="${1:-}"
if [[ -z "$DEST" ]]; then
  echo "Usage: bash scripts/export_public_repo.sh <destination_dir>" >&2
  exit 1
fi
if [[ -e "$DEST" ]]; then
  echo "Destination already exists: $DEST" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$DEST"

git -C "$ROOT" ls-files -z | while IFS= read -r -d '' rel; do
  case "$rel" in
    # Exclude private/personal agent config, reference photos, internal plans/reels/chronicles, Unix-only symlinks, and abandoned test scenes
    .agents/*|refs/*|workers/*|docs/archive/*|docs/auntie_*.md|plan/*|showcase/*|web/scenes|IMG_*.jpg|infinite-scenes-sketch.jpg|scenes/01-dusk-street/*)
      continue
      ;;
    # Inside scenes/, keep clean manifests & source scripts; exclude internal dev logs, scratch specs, offline kinematics, build caches, and heavy binaries
    scenes/*)
      case "$rel" in
        */STATE.md|*/climb.md|*/BOTANY_MASTER_PLAN.md|*/botany_catalog/index.html|*/score/*|*/plate/repair/*|*/motion/review/*|*/bundle/bundle_before_*|*/bundle/.build_state.json|*/actors/*/kinematics.json|*_atlas_spec.json|*/rain_drum_spec.json|*/hillclimb_history.json)
          continue
          ;;
        *.md|*.json|*.py|*.mjs|*.js|*.html|*.css|*.txt|*.sh|*.toml) ;;
        *) continue ;;
      esac
      ;;
    *.bin|*.hmesh|*.qrig|*.smesh|*.hcloud|*.vgm|*.hskin|*.blend|*.glb|*.mp4|*.wav|*.mp3|*.exr|*.ktx2)
      continue
      ;;
  esac
  mkdir -p "$DEST/$(dirname "$rel")"
  cp -Pp "$ROOT/$rel" "$DEST/$rel"
done

git -C "$DEST" init -b main >/dev/null
echo "Exported clean public repository to $DEST:"
du -sh "$DEST"
echo "Next steps:"
echo "  cd $DEST && git add . && git commit -m 'init'"
