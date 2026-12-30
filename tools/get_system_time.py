import time
from datetime import datetime

def get_system_time():
    """Get the current system time with timestamp."""
    return {
        'timestamp': time.time(),
        'datetime': datetime.now().isoformat(),
        'formatted': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
