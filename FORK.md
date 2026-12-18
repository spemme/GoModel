# Fork maintenance — commandcode-provider

Branch: `feature/commandcode-provider/hermes` → PR to `ENTERPILOT/GoModel:main`.
Image: `ghcr.io/spemme/gomodel:fork-commandcode-<date>` + `fork-commandcode-<sha7>`, built by `.github/workflows/fork-image.yml` (public repo → free runners + free public package).

## Upstream sync cadence (every GoModel release)

1. `git fetch upstream && git merge upstream/main` on the fork branch; resolve conflicts, then `go test ./internal/providers/commandcode/... ./internal/providers/opencodego/...`.
2. Push triggers a new fork image build automatically.
3. NAS: update the image tag in the TrueNAS app to the new `fork-commandcode-<date>`; rollback = previous tag (note: a `commandcode` credential row in `gomodel.db` must be removed or disabled before downgrading to an upstream image without the type).

## Exit

Once upstream merges the PR: point the gateway back at the upstream image and archive the fork. Until then the fork is permanent maintenance — merge at every upstream release, or the gateway falls behind (security fixes included).

Head: `feature/commandcode-provider/hermes` @ 6382bc4f (provider + CI + prefix routing + override fix). Live on the NAS since 2026-12-18 (`fork-commandcode-20261218-165347`). ZDR/session header come from the adapter (`COMMANDCODE_ZDR=1` env); there is deliberately no workflow/guardrail for CC anymore. Cost: €0 (public repo).
