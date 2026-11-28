// Wiring probe: IMU (LSM6DS3) on SDA=15/SCL=4, servo bus on UART2 (16/17, both
// directions). Only reads and pings; nothing moves.
#include <Arduino.h>
#include <Wire.h>

int ping(int id) {
  uint8_t pkt[] = {0xFF, 0xFF, (uint8_t)id, 2, 0x01, 0};
  pkt[5] = ~(pkt[2] + pkt[3] + pkt[4]);
  while (Serial2.available()) Serial2.read();
  Serial2.write(pkt, 6);
  Serial2.flush();
  uint32_t t = micros();
  int n = 0;
  while (micros() - t < 3000) if (Serial2.available()) { Serial2.read(); n++; }
  return n;
}

void setup() {
  Serial.begin(115200);
  delay(500);
  pinMode(15, INPUT); pinMode(4, INPUT); delay(2);
  Serial.printf("no pullup: SDA=%d SCL=%d\n", digitalRead(15), digitalRead(4));
  pinMode(15, INPUT_PULLUP); pinMode(4, INPUT_PULLUP); delay(2);
  Serial.printf("internal pullup: SDA=%d SCL=%d\n", digitalRead(15), digitalRead(4));
  int i2c[][2] = {{15, 4}, {4, 15}};
  for (auto &q : i2c) for (uint32_t hz : {10000, 100000}) {
    Wire.begin(q[0], q[1], hz);
    Wire.setTimeOut(10);
    int found = 0;
    for (int addr = 1; addr < 127; addr++) {
      Wire.beginTransmission(addr);
      if (Wire.endTransmission() == 0) {
        found++;
        Wire.beginTransmission(addr); Wire.write(0x0F); Wire.endTransmission(false);
        Wire.requestFrom(addr, 1);
        Serial.printf("I2C SDA=%d SCL=%d %u Hz: device 0x%02X WHO_AM_I=0x%02X\n", q[0], q[1], hz, addr, Wire.available() ? Wire.read() : -1);
      }
    }
    if (!found) Serial.printf("I2C SDA=%d SCL=%d %u Hz: nothing\n", q[0], q[1], hz);
    Wire.end();
  }
  int pairs[][2] = {{16, 17}, {17, 16}};
  for (auto &p : pairs) {
    pinMode(p[0], INPUT); delay(2);
    Serial.printf("UART RX=%d idle level %d:", p[0], digitalRead(p[0]));
    Serial2.begin(1000000, SERIAL_8N1, p[0], p[1]);
    for (int id = 1; id <= 6; id++) Serial.printf(" id%d=%d", id, ping(id));
    Serial.println();
    Serial2.end();
  }
  Serial.println("PROBE DONE");
}

void loop() {}
