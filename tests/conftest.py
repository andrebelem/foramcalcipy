"""Shared pytest configuration for the ForamCalcipy test suite.

Forces matplotlib onto the non-interactive ``Agg`` backend before anything
else has a chance to import ``matplotlib.pyplot``. Without this,
``app/foramcalcipy_app.py``'s ``st.pyplot(fig)`` call -- exercised by
``tests/test_validation_plan.py`` via ``streamlit.testing.v1.AppTest``, which
runs the app script in a background thread -- picks up whichever interactive
GUI backend happens to be available on the machine (e.g. ``TkAgg``) and
crashes the interpreter at process exit with a cross-thread Tcl/Tk teardown
error. This has no effect on the app's actual runtime behavior (Streamlit's
own ``st.pyplot`` rendering does not depend on which backend matplotlib is
configured with, only on being able to build a ``Figure``) and no effect
outside the test process -- it is test-infrastructure only, not a change to
any scientific or frontend code.
"""

import matplotlib

matplotlib.use("Agg")

