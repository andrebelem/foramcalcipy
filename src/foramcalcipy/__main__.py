"""``python -m foramcalcipy <status|verify|install|path|manifest>``: environmental-data
management, identical to the ``foramcalcipy-data`` console script."""

from foramcalcipy.datasets import main

raise SystemExit(main())
