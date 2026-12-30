"""Pretends to be a sensor board: sends one "movement detected" message to the farm system.

    python simulate_sensor.py YOUR_SENSOR_KEY                       (same computer)
    python simulate_sensor.py YOUR_SENSOR_KEY http://192.168.1.10:5000   (another computer on the network)

The key is shown on the Sensors page. Use it to test the connection before a real board is installed.
"""
import sys
import requests

if len(sys.argv) < 2:
    raise SystemExit("Usage: python simulate_sensor.py SENSOR_KEY [server address]")
key = sys.argv[1]
server = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:5000").rstrip("/")
try:
    r = requests.post(server + "/api/sensor_event", json={"key": key}, timeout=10)
except Exception as exc:
    raise SystemExit(f"Could not reach {server}: {exc}\nIs the program running? Is SMART_FARM_HOST=0.0.0.0 set if you are on another computer?")
if r.status_code == 401:
    print("The server does not know this key. Copy it again from the Sensors page.")
elif r.ok:
    j = r.json()
    print("Movement sent." if j.get("counted") else "Received, but ignored because the sensor was triggered a moment ago.")
else:
    print("The server answered", r.status_code, r.text[:200])