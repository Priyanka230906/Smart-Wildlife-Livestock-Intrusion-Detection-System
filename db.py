import os
import mysql.connector
from mysql.connector import Error

def get_connection():
    try:
        return mysql.connector.connect(
            host=os.environ.get("DB_HOST", "127.0.0.1"),
            port=int(os.environ.get("DB_PORT", "3306")),
            user=os.environ.get("DB_USER", "root"),
            password=os.environ.get("DB_PASSWORD", ""),
            database=os.environ.get("DB_NAME", "smart_farm_protection"),
            connection_timeout=3
        )
    except Error:
        return None

def _ensure_column(cur, table, column, ddl):
    """Add a column to an existing table if it is not there yet (so older databases keep working)."""
    cur.execute(f"SHOW COLUMNS FROM {table} LIKE %s", (column,))
    if cur.fetchone() is None:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")

def init_db():
    conn = get_connection()
    if conn is None:
        raise RuntimeError("MySQL is not available.")
    try:
        cur = conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            full_name VARCHAR(120) NOT NULL,
            email VARCHAR(190) NOT NULL UNIQUE,
            phone VARCHAR(30),
            password_hash VARCHAR(255) NOT NULL,
            created_at DATETIME NOT NULL
        ) ENGINE=InnoDB""")
        cur.execute("""CREATE TABLE IF NOT EXISTS cameras (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            name VARCHAR(120) NOT NULL,
            location VARCHAR(255),
            stream_url TEXT NOT NULL,
            camera_type VARCHAR(40) DEFAULT 'IP Camera',
            created_at DATETIME NOT NULL,
            CONSTRAINT fk_cameras_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        ) ENGINE=InnoDB""")
        cur.execute("""CREATE TABLE IF NOT EXISTS incidents (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            animal VARCHAR(80) NOT NULL,
            confidence FLOAT NOT NULL,
            source_name VARCHAR(255),
            source_type VARCHAR(30) NOT NULL,
            camera_zone VARCHAR(255),
            incident_status VARCHAR(30) DEFAULT 'Active',
            deterrence_status VARCHAR(30) DEFAULT 'Not triggered',
            image_name VARCHAR(255) NULL,
            resolved_at DATETIME NULL,
            created_at DATETIME NOT NULL,
            CONSTRAINT fk_incidents_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        ) ENGINE=InnoDB""")
        cur.execute("""CREATE TABLE IF NOT EXISTS user_settings (
            user_id INT PRIMARY KEY,
            forest_helpline VARCHAR(30) NOT NULL DEFAULT '1926',
            escalation_seconds INT NOT NULL DEFAULT 120,
            updated_at DATETIME NOT NULL,
            CONSTRAINT fk_settings_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        ) ENGINE=InnoDB""")
        cur.execute("""CREATE TABLE IF NOT EXISTS sensors (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            name VARCHAR(80) NOT NULL,
            zone VARCHAR(120),
            api_key VARCHAR(64) NOT NULL UNIQUE,
            created_at DATETIME NOT NULL,
            CONSTRAINT fk_sensors_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        ) ENGINE=InnoDB""")
        cur.execute("""CREATE TABLE IF NOT EXISTS sensor_events (
            id INT AUTO_INCREMENT PRIMARY KEY,
            sensor_id INT NOT NULL,
            user_id INT NOT NULL,
            created_at DATETIME NOT NULL,
            CONSTRAINT fk_events_sensor FOREIGN KEY (sensor_id) REFERENCES sensors(id) ON DELETE CASCADE
        ) ENGINE=InnoDB""")
        _ensure_column(cur, "user_settings", "telegram_chat_ids", "telegram_chat_ids VARCHAR(300) NOT NULL DEFAULT ''")
        _ensure_column(cur, "user_settings", "heartbeat_minutes", "heartbeat_minutes INT NOT NULL DEFAULT 0")
        _ensure_column(cur, "user_settings", "auto_start_cameras", "auto_start_cameras TINYINT NOT NULL DEFAULT 0")
        _ensure_column(cur, "user_settings", "siren_on_url", "siren_on_url VARCHAR(255) NOT NULL DEFAULT ''")
        _ensure_column(cur, "user_settings", "siren_off_url", "siren_off_url VARCHAR(255) NOT NULL DEFAULT ''")
        _ensure_column(cur, "incidents", "image_name", "image_name VARCHAR(255) NULL")
        _ensure_column(cur, "incidents", "resolved_at", "resolved_at DATETIME NULL")
        conn.commit()
        cur.close()
    finally:
        conn.close()