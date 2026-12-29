import os
local_hosty_baz_path = os.environ.get("LOCAL_HOSTS_FILE")

local_sql_file_path = os.environ.get("LOCAL_SQL_FILE")


local_config_indices = {
    'user': (0, 1),
    'password': (1, 1),
    'host': (2, 1),
    'port': (3, 1),
    'database': (4, 1)
}

# Server configuration
server_hosty_baz_path = os.environ.get("SERVER_HOSTS_FILE")


server_sql_file_path = os.environ.get("SERVER_SQL_FILE")


server_config_indices = {
    'database': (9, 0),
    'host': (9, 2),
    'user': (9, 4),
    'password': (9, 5),
    'port': (9, 3)
    }

