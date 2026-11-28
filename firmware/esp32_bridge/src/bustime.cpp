// Bus timing test: watches the RX pin itself (not the UART driver) to see
// when the servos really start and stop answering. Reads only.
#include <Arduino.h>
#include "soc/gpio_struct.h"

#define PIN_RX2 16
#define PIN_TX2 17

void send_pkt(uint8_t *p, int n) {
  uint8_t s = 0;
  for (int i = 2; i < n - 1; i++) s += p[i];
  p[n - 1] = ~s;
  while (Serial2.available()) Serial2.read();
  Serial2.write(p, n);
  Serial2.flush();
}

// After the request is sent: time of first falling edge, last edge, bytes.
void measure(const char *name, uint8_t *p, int n) {
  uint32_t first = 0, last_edge = 0, edges = 0;
  for (int rep = 0; rep < 20; rep++) {
    send_pkt(p, n);
    uint32_t t0 = micros(), f = 0, l = 0;
    int prev = 1;
    while (micros() - t0 < 8000) {
      int v = (GPIO.in >> PIN_RX2) & 1;
      if (v != prev) { uint32_t t = micros() - t0; if (!f) f = t; l = t; edges++; prev = v; }
    }
    first += f; last_edge += l;
    delay(2);
    while (Serial2.available()) Serial2.read();
  }
  Serial.printf("%-28s first reply edge %4u us, last edge %4u us after the request\n", name, first / 20, last_edge / 20);
}

void setup() {
  Serial.begin(115200);
  Serial2.begin(1000000, SERIAL_8N1, PIN_RX2, PIN_TX2);
  delay(500);
}

void loop() {
  uint8_t ping[] = {0xFF, 0xFF, 1, 2, 0x01, 0};
  uint8_t rd2[] = {0xFF, 0xFF, 1, 4, 0x02, 56, 2, 0};
  uint8_t rd15[] = {0xFF, 0xFF, 1, 4, 0x02, 56, 15, 0};
  uint8_t s2[] = {0xFF, 0xFF, 0xFE, 10, 0x82, 56, 2, 1, 2, 3, 4, 5, 6, 0};
  uint8_t s15[] = {0xFF, 0xFF, 0xFE, 10, 0x82, 56, 15, 1, 2, 3, 4, 5, 6, 0};
  uint8_t s15_1[] = {0xFF, 0xFF, 0xFE, 5, 0x82, 56, 15, 1, 0};
  measure("ping id1", ping, sizeof(ping));
  measure("read id1 2 bytes", rd2, sizeof(rd2));
  measure("read id1 15 bytes", rd15, sizeof(rd15));
  measure("sync read 1 servo 15 bytes", s15_1, sizeof(s15_1));
  measure("sync read 6 servos 2 bytes", s2, sizeof(s2));
  measure("sync read 6 servos 15 bytes", s15, sizeof(s15));
  Serial.println("DONE");
  delay(100000);
}
