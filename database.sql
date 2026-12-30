CREATE DATABASE IF NOT EXISTS smart_farm_protection CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE smart_farm_protection;

CREATE TABLE IF NOT EXISTS users (
  id INT AUTO_INCREMENT PRIMARY KEY,
  full_name VARCHAR(120) NOT NULL,
  email VARCHAR(190) NOT NULL UNIQUE,
  phone VARCHAR(30),
  password_hash VARCHAR(255) NOT NULL,
  created_at DATETIME NOT NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS cameras (
  id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT NOT NULL,
  name VARCHAR(120) NOT NULL,
  location VARCHAR(255),
  stream_url TEXT NOT NULL,
  camera_type VARCHAR(40) DEFAULT 'IP Camera',
  created_at DATETIME NOT NULL,
  CONSTRAINT fk_cameras_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS incidents (
  id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT NOT NULL,
  animal VARCHAR(80) NOT NULL,
  confidence FLOAT NOT NULL,
  source_name VARCHAR(255),
  source_type VARCHAR(30) NOT NULL,
  camera_zone VARCHAR(255),
  incident_status VARCHAR(30) DEFAULT 'Active',
  deterrence_status VARCHAR(30) DEFAULT 'Not triggered',
  created_at DATETIME NOT NULL,
  CONSTRAINT fk_incidents_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;
