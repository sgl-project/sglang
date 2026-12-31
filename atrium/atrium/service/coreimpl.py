# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The directory core the service builds: ``ATRIUM_SVC_IMPL``, read once when the service is constructed. This package
has the Python core alone (``atrium.core.directory.Directory``): unset or ``python`` builds it; any other value stops
the service at its start with one log line and exit status ``EXIT_REFUSED``."""
import os

#: the exit status of a service that stops on a core it does not have
EXIT_REFUSED = 3


def chosen() -> str:
    """ATRIUM_SVC_IMPL at the service's start: ``python``, or the service stops (SystemExit: no handler's ``except
    Exception`` keeps it running)."""
    impl = os.environ.get("ATRIUM_SVC_IMPL", "python")
    if impl != "python":
        print(f"[atrium-svc] REFUSED ATRIUM_SVC_IMPL={impl}: unknown core (this package has only the Python core: "
              "unset or python)", flush=True)
        raise SystemExit(EXIT_REFUSED)
    return impl
