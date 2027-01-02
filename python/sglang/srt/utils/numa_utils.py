"""``sglang.srt.numa_utils`` under the name that the runtime imports.

Both names are one module, so a patch or hook on either reaches both.
"""

import sys

from sglang.srt import numa_utils

sys.modules[__name__] = numa_utils
