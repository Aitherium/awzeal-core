# awzeal — Commercial License

Copyright 2026 Aitherium. All rights reserved except as granted below.

SPDX-License-Identifier: `AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial`

## Dual licensing

From `v1.1` onward, the `main` branch of `awzeal-core` is dual-licensed. You may use it under **either** of these:

1. **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. The full text is in [`LICENSE`](../LICENSE). This is free for open-source, research, academic, personal and community use, as long as you meet the AGPL-3.0 conditions.
2. **The Aitherium Commercial License (`LicenseRef-Aitherium-Commercial`)**. This is a separate written agreement with Aitherium. It lets you use, modify, embed and distribute awzeal **without** the AGPL-3.0 copyleft and network-source obligations.

## When you need the commercial license

AGPL-3.0 is a strong copyleft licence. You need a commercial licence from Aitherium if you do any of the following and do not want to release your own source code under AGPL-3.0:

- **Proprietary distribution.** You ship awzeal, or a modified version, or a larger work that links or embeds it (statically, dynamically via `dlopen`/`ctypes`, or as a bundled engine), inside a closed-source product, appliance, SDK, firmware image, container image or installer.
- **Hosted / SaaS deployment.** You run a modified version of awzeal as a network service, for example an OpenAI-compatible inference API, a hosted agent platform or a managed GPU service, without offering its complete corresponding source to every user who interacts with it over the network (AGPL-3.0 section 13).
- **OEM, white-label or reseller use.** You resell or white-label the engine, or bundle it into a commercial platform under your own licence terms.
- **Procurement needs.** Your organisation's policy does not allow AGPL-3.0 components, or you need warranties, indemnification, support SLAs or other terms that the AGPL-3.0 excludes.

If you use awzeal unmodified and internally, or you publish your full corresponding source under AGPL-3.0, you do not need a commercial licence.

## What the commercial license covers

Terms are agreed case by case. They usually include:

- the right to use, modify, embed and distribute awzeal in proprietary products and hosted services without AGPL-3.0 obligations;
- optional support, maintenance, priority fixes and integration help;
- optional access to Aitherium's production deployments of the full sovereign distribution (**awnix**, **AitherOS**, **awdk** and **awsh**): production 3-plane kernel boundary, `AitherSecrets` integration, signed-ontology-slab tooling, `AitherKVCache` fleet orchestration and multi-node mesh routing. The techniques behind these, for example D3/D11 and D12, are still described publicly in `DEFENSIVE_PUBLICATION.md`, and the reference code shipped here stays available under this repository's licences;
- the warranty and indemnification terms that both parties agree.

## AitherZeal-35B Weights, Adapter Redistribution & OEM Runtime Bundling

- **Upstream base model & licence:** `AitherZeal-35B` (`Qwen4-35B-A3B`) builds on the upstream Qwen4-35B-A3B open-weight release (Apache-2.0) and PrismML PTQ1_0 ternary/QAT methodology. LoRA adapters you train on your own datasets (`adapter.gguf`) belong to you — Aitherium asserts **zero** copyright claim over independently trained adapter weights.
- **Redistributing adapters trained for AitherZeal-35B:** You may freely distribute your own LoRA adapter weights (`adapter.gguf`) for personal, open-source, or commercial end-user products, provided you preserve upstream Apache-2.0 attribution (`NOTICE`) for the base model weights if redistributed alongside them.
- **Bundling the `awzeal-core` runtime inside a desktop/OEM product:** Under AGPL-3.0-or-later, bundling `awzeal-core` requires offering complete corresponding source for any modifications; for closed-source OEM desktop/appliance distribution (e.g., bundling `libawzeal_qwen4_v2.dll` inside a commercial Windows application), Aitherium issues a written OEM commercial grant via `david@aitherium.com` (royalty-free developer/partner tiers available for ecosystem builders).

## Contact

**Aitherium** — `david@aitherium.com`

Please include your organisation, the intended use (distribution, hosted service, OEM or internal), the expected deployment scale and the hardware targets.

## Relationship to `v1.0.0` and the defensive publication

- The tag **`v1.0.0`** (commit `f956fdb`) was published under the **Apache License 2.0**. That grant cannot be revoked. Anyone may keep using, modifying and redistributing the `v1.0.0` code under Apache-2.0, including its express patent licence.
- The 18 techniques **D1–D18** described in [`DEFENSIVE_PUBLICATION.md`](../DEFENSIVE_PUBLICATION.md) are public prior art from their publication date. Changing the licence of later code does not change that. Aitherium is not seeking patent protection for them.
- The AGPL-3.0 / commercial dual licence governs `main` from `v1.1` onward. In practice it covers code that is new or changed after `v1.0.0`. Code identical to `v1.0.0` can still be taken under Apache-2.0 from that tag.

## Third-party components

Third-party material in this repository stays under its own licence. The notices are in [`NOTICE`](../NOTICE) and [`third_party_licenses/`](../third_party_licenses/). The included MIT and Apache-2.0 upstream licences are compatible with AGPL-3.0. A commercial licence from Aitherium covers only Aitherium's own copyright. It does not change your obligations under those third-party licences, which are permissive and only require attribution.

## Contributions

Aitherium can only offer the commercial licence for code it has the rights to. Outside contributions to `main` are therefore accepted under AGPL-3.0-or-later **and** a contributor licence grant that lets Aitherium also distribute them under the commercial licence. Please contact `david@aitherium.com` before you open a substantial pull request.

*This file is a summary of the licensing model, not the commercial agreement itself. Only a written agreement signed by Aitherium grants commercial-licence rights.*
