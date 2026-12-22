# Licensing

`SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial`

Copyright (C) 2026 Jürgen Kozyrev.

The scripts in this repository are dual-licensed, on the same terms as the engine
([intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server)):

1. **GNU Affero General Public License, version 3 only.** The full text is in [LICENSE](LICENSE).
2. **A commercial license**, by written agreement with the copyright holder. The engine's
   [LICENSING.md](https://github.com/urakozz/intel-arc-inference-server/blob/main/LICENSING.md) says how to ask
   and links the template.

This page is a plain-language summary, not legal advice. Where it and the license text disagree, the license text
wins.

## What you make with the scripts

A model export you make with these scripts is not covered by this repository's license. It is a form of the model
you started from and carries that model's license. Running the scripts, changed or not, on your own machines
obliges you to nothing.

## Third-party code

A file that names another license in its own `SPDX-License-Identifier` header stays under that license. Today
these are the files under `tools/oracle/third_party/` and the reference ports that follow Apache-2.0 code closely
(marked `Apache-2.0` in their headers). The Apache-2.0 text is in `LICENSES/Apache-2.0.txt`.

`tools/quantize/auto-round-local.patch` is a change to [AutoRound](https://github.com/intel/auto-round)
(Apache-2.0) and is offered under Apache-2.0 as well.

The function `exp_engine` in `tools/oracle/nemotron_mamba_ops.py` follows the single precision exp of
[SLEEF](https://github.com/shibatch/sleef), Copyright Naoki Shibata and contributors 2010 - 2025, under BSL-1.0. The
license text is in `LICENSES/BSL-1.0.txt`.

## Contributions

Contributions are accepted under the engine's contributor grant
([CLA.md](https://github.com/urakozz/intel-arc-inference-server/blob/main/CLA.md)), with this repository as the
project.
