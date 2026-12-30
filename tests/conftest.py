import logging

import brian2 as b2

# keep Brian2's own log messages out of the test output
b2.BrianLogger.log_level_error()
logging.getLogger("brian2").setLevel(logging.ERROR)
