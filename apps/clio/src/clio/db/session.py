from common.db.session import get_db_session as _get_db_session
from common.db.session import get_engine


def get_db_session(*, keep_connection: bool = True):
    return _get_db_session('clio', keep_connection=keep_connection)


def get_clio_engine():
    return get_engine('clio')
