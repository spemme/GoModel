# Fork-onderhoud — commandcode-provider

Branch: `feature/commandcode-provider/hermes` → PR naar `ENTERPILOT/GoModel:main`.
Image: `ghcr.io/spemme/gomodel:fork-commandcode-<datum>` + `fork-commandcode-<sha7>`, gebouwd door `.github/workflows/fork-image.yml` (publieke repo → gratis runners + gratis public package).

## Upstream-syncritme (elke GoModel-release)

1. `git fetch upstream && git merge upstream/main` op de fork-branch; conflicten oplossen, dan `go test ./internal/providers/commandcode/... ./internal/providers/opencodego/...`.
2. Push triggert automatisch een nieuwe fork-image-build.
3. NAS: image-tag in de TrueNAS-app bijwerken naar de nieuwe `fork-commandcode-<datum>`; rollback = vorige tag (let op: een `commandcode`-credentialrij in `gomodel.db` moet vóór een downgrade naar een upstream-image zonder het type verwijderd/uitgeschakeld zijn).

## Exit

Zodra upstream de PR merged: gateway terug naar het upstream-image, fork archiveren. Tot dan is de fork permanent onderhoud — bij elke upstream-release mergen, anders loopt de gateway achter (beveiligingsfixes inbegrepen).

Head: `feature/commandcode-provider/hermes` @ 6382bc4f (provider + CI + prefixrouting + overridefix). Live op de NAS sinds 2026-12-18 (`fork-commandcode-20261218-165347`). ZDR/sessieheader komen uit de adapter (`COMMANDCODE_ZDR=1` env); er is bewust géén workflow/guardrail meer voor CC. Kosten: €0 (publieke repo).
