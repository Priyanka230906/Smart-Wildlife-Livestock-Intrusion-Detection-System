// Smart Farm Protection - motion sensor board (ESP32 + PIR sensor)
// Sends "movement detected" to the farm computer over the farm Wi-Fi.
//
// Wiring (HC-SR501 type PIR sensor):
//   PIR VCC -> ESP32 VIN (5V)     PIR GND -> ESP32 GND     PIR OUT -> ESP32 pin 27
// Fill in the four values below, then upload the sketch with the Arduino IDE (board: ESP32 Dev Module).
// This sketch has not been run on real hardware by the author of the project; test it on the bench first.

#include <WiFi.h>
#include <HTTPClient.h>

const char* WIFI_SSID     = "YOUR_FARM_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_URL    = "http://192.168.1.10:5000/api/sensor_event";   // address of the farm computer
const char* SENSOR_KEY    = "PASTE_THE_KEY_FROM_THE_SENSORS_PAGE";

const int PIR_PIN = 27;
const unsigned long MIN_GAP_MS = 10000;   // send at most one message every 10 seconds
unsigned long lastSent = 0;

void connectWifi() {
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println(" connected");
}

void setup() {
  Serial.begin(115200);
  pinMode(PIR_PIN, INPUT);
  connectWifi();
  Serial.println("PIR sensors need about a minute to warm up after power-on.");
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWifi();
  }
  if (digitalRead(PIR_PIN) == HIGH && millis() - lastSent > MIN_GAP_MS) {
    HTTPClient http;
    http.begin(SERVER_URL);
    http.addHeader("Content-Type", "application/json");
    String body = String("{\"key\":\"") + SENSOR_KEY + "\"}";
    int code = http.POST(body);
    Serial.print("Movement sent, answer: ");
    Serial.println(code);
    http.end();
    lastSent = millis();
  }
  delay(200);
}