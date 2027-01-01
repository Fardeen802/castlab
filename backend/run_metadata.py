"""Identity and random seed recorded for each training experiment."""
from datetime import datetime, timezone
import secrets
import uuid


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def new_run(previous_seed=None):
    seed = secrets.randbits(31)
    while seed == previous_seed:
        seed = secrets.randbits(31)
    return {'run_id': uuid.uuid4().hex, 'seed': seed, 'started_at': timestamp(), 'completed_at': None}
