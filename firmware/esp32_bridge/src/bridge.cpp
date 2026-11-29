// Trotter ESP32 bridge: USB serial (laptop) <-> servo bus (UART2) + IMU (I2C).
//
// The ESP runs its own 200 Hz loop. Every 5 ms:
//   1. the newest targets from the laptop, if any: one sync write (no reply)
//   2. one sync read of registers 56-70 of all six servos
//   3. one IMU read
//   4. one STATE frame to the laptop (pushed, not asked for)
// so the laptop never waits on a round trip: it just sends targets and reads
// the newest state. One-off settings (torque, gains, ...) still go through as
// single Feetech packets (RAW), handled between ticks.
//
// Frames, both directions: A5 5A type len payload... sum
//   (sum = ~(type + len + payload bytes) & 0xFF, like the Feetech protocol)
// Laptop -> ESP:
//   RAW   (1): one Feetech packet; sent on the bus between ticks, the reply
//              comes back as a RAW frame (empty if none).
//   PING  (3): heartbeat, answered with HELLO.
//   SYNCW (6): one Feetech sync-write packet (targets). Only the newest is
//              kept; sent at the start of the next tick, no reply.
// ESP -> laptop:
//   RAW   (1): servo reply bytes.
//   HELLO (4): text "trotter-esp32 v2 ...".
//   STATE (5): seq u32, t_us u32, syncw_count u16, tick_us u16 (time the
//              tick's bus + I2C work took), imu_ok u8, 14 bytes LSM6DS3
//              registers 0x20-0x2D (temp, gyro xyz, accel xyz, int16 LE),
//              servo_mask u8 (bit i: id i+1 answered), 6 x 15 bytes servo
//              registers 56-70 (ids 1..6, zeros if no reply), bus_us u16
//              (time of the bus part alone). 120 bytes.
// Watchdog: once the laptop has sent anything, silence for WATCHDOG_MS
// switches all servos' torque off (broadcast), e.g. if the cable comes out.
#include <Arduino.h>
#include <Wire.h>

#define PIN_SDA 15
#define PIN_SCL 4
#define PIN_RX2 16
#define PIN_TX2 17

const uint32_t USB_BAUD = 1000000;  // CH340: 921600 is garbled, 1000000 is clean
const uint32_t BUS_BAUD = 1000000;
const uint8_t IMU_ADDR = 0x6B;
const uint32_t TICK_US = 5000;  // 200 Hz
const uint32_t WATCHDOG_MS = 1000;
const int N_SERVOS = 6;          // ids 1..6
const uint8_t STATE_REG = 56, STATE_LEN = 15;

enum { F_RAW = 1, F_PING = 3, F_HELLO = 4, F_STATE = 5, F_SYNCW = 6 };

uint32_t seq = 0, next_tick = 0, last_host_ms = 0, wd_trips = 0, imu_retry_ms = 0;
uint32_t retries = 0, retry_fails = 0;  // single-servo re-reads after a bad sync-read reply
uint16_t syncw_count = 0;
bool host_seen = false, imu_ok = false;
uint8_t syncw[256];
int syncw_len = 0;  // pending sync write (0 = none)
uint8_t raw_cmd[256];
int raw_len = 0;    // pending RAW packet (0 = none)

void send_frame(uint8_t type, const uint8_t *data, uint8_t len) {
  uint8_t head[4] = {0xA5, 0x5A, type, len};
  uint8_t sum = type + len;
  for (int i = 0; i < len; i++) sum += data[i];
  sum = ~sum;
  Serial.write(head, 4);
  if (len) Serial.write(data, len);
  Serial.write(&sum, 1);
}

// ---- IMU ----
bool imu_write(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool imu_init() {
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(0x0F);  // WHO_AM_I
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(IMU_ADDR, (uint8_t)1) != 1) return false;
  uint8_t who = Wire.read();
  if (who != 0x69 && who != 0x6A) return false;
  return imu_write(0x12, 0x44)     // CTRL3_C: block data update, address auto-increment
         && imu_write(0x10, 0x64)  // CTRL1_XL: accel 416 Hz, +-16 g
         && imu_write(0x11, 0x68); // CTRL2_G: gyro 416 Hz, +-1000 dps
}

bool imu_read(uint8_t *out) {  // 14 bytes
  if (!imu_ok) {
    if (millis() - imu_retry_ms > 1000) {
      imu_retry_ms = millis();
      imu_ok = imu_init();
    }
    return false;
  }
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(0x20);
  bool ok = Wire.endTransmission(false) == 0 && Wire.requestFrom(IMU_ADDR, (uint8_t)14) == 14;
  for (int i = 0; i < 14; i++) out[i] = ok ? Wire.read() : 0;
  if (!ok) imu_ok = false;  // re-initialise next time (wire came loose, IMU reset...)
  return ok;
}

// ---- servo bus ----
void bus_send(const uint8_t *p, int n) {
  while (Serial2.available()) Serial2.read();
  Serial2.write(p, n);
  Serial2.flush();
}

// Sync read of STATE_REG..+STATE_LEN for ids 1..N; fills out[id-1], returns
// the mask of servos that answered with a valid packet.
uint8_t servo_sync_read(uint8_t out[][STATE_LEN]) {
  uint8_t pkt[8 + N_SERVOS] = {0xFF, 0xFF, 0xFE, (uint8_t)(4 + N_SERVOS), 0x82, STATE_REG, STATE_LEN};
  uint8_t sum = 0;
  for (int i = 0; i < N_SERVOS; i++) pkt[7 + i] = i + 1;
  for (int i = 2; i < 7 + N_SERVOS; i++) sum += pkt[i];
  pkt[7 + N_SERVOS] = ~sum;
  bus_send(pkt, sizeof(pkt));

  const int each = 6 + STATE_LEN, total = N_SERVOS * each;
  uint8_t buf[total];
  // One blocking read inside the UART driver: returns as soon as all replies
  // are in (~1.4 ms on the wire), or after the timeout if a servo is missing.
  // Don't poll available() in a tight loop instead: in this Arduino core
  // every call takes a lock with interrupts off, which delays the UART
  // interrupt that delivers the bytes (that cost ~2.4 ms per tick).
  int m = Serial2.readBytes(buf, total);
  uint8_t mask = 0;
  for (int i = 0; i + each <= m;) {  // FF FF id len err data... sum
    if (buf[i] != 0xFF || buf[i + 1] != 0xFF || buf[i + 3] != STATE_LEN + 2) { i++; continue; }
    uint8_t id = buf[i + 2], s = 0;
    for (int k = 2; k < each - 1; k++) s += buf[i + k];
    if ((uint8_t)~s == buf[i + each - 1] && id >= 1 && id <= N_SERVOS) {
      memcpy(out[id - 1], buf + i + 5, STATE_LEN);
      mask |= 1 << (id - 1);
      i += each;
    } else {
      i++;
    }
  }
  return mask;
}

// Single read of STATE_REG..+STATE_LEN from one servo (retry after a bad
// sync-read reply). Returns true and fills out if a valid packet came back.
bool servo_read_one(uint8_t id, uint8_t *out) {
  uint8_t pkt[8] = {0xFF, 0xFF, id, 4, 0x02, STATE_REG, STATE_LEN, 0};
  pkt[7] = ~(pkt[2] + pkt[3] + pkt[4] + pkt[5] + pkt[6]);
  bus_send(pkt, sizeof(pkt));
  const int each = 6 + STATE_LEN;
  uint8_t buf[each];
  Serial2.setTimeout(1);
  int m = Serial2.readBytes(buf, each);
  Serial2.setTimeout(3);
  if (m != each || buf[0] != 0xFF || buf[1] != 0xFF || buf[2] != id || buf[3] != STATE_LEN + 2) return false;
  uint8_t s = 0;
  for (int k = 2; k < each - 1; k++) s += buf[k];
  if ((uint8_t)~s != buf[each - 1]) return false;
  memcpy(out, buf + 5, STATE_LEN);
  return true;
}

void raw_transfer(const uint8_t *p, int n) {
  bus_send(p, n);
  uint8_t out[255];
  int m = 0;
  bool broadcast = n >= 5 && p[2] == 0xFE;
  bool sync_read = n >= 7 && p[4] == 0x82;
  int expected = sync_read ? (p[3] - 4) * (6 + p[6]) : -1;
  if (!broadcast || sync_read) {
    uint32_t t0 = micros(), last = t0;
    while (m < (int)sizeof(out)) {
      delayMicroseconds(20);  // don't starve the UART interrupt (see servo_sync_read)
      while (Serial2.available() && m < (int)sizeof(out)) {
        out[m++] = Serial2.read();
        last = micros();
      }
      if (expected > 0 ? m >= expected : (m >= 4 && m >= 4 + out[3])) break;
      uint32_t now = micros();
      if (m == 0 && now - t0 > 5000) break;
      if (m > 0 && now - last > 1500) break;
    }
  }
  send_frame(F_RAW, out, m);
}

void torque_off_all() {
  uint8_t pkt[] = {0xFF, 0xFF, 0xFE, 4, 0x03, 40, 0, 0};
  pkt[7] = ~(pkt[2] + pkt[3] + pkt[4] + pkt[5] + pkt[6]);
  bus_send(pkt, sizeof(pkt));
}

// ---- laptop link ----
uint8_t rx[262];
int rx_len = 0;

void handle_frame(uint8_t type, const uint8_t *data, uint8_t len) {
  last_host_ms = millis();
  host_seen = true;
  if (type == F_SYNCW) {
    memcpy(syncw, data, len);
    syncw_len = len;  // newest wins
  } else if (type == F_RAW) {
    if (raw_len) raw_transfer(raw_cmd, raw_len);  // one still waiting: do it now
    memcpy(raw_cmd, data, len);
    raw_len = len;
  } else if (type == F_PING) {
    char text[64];
    int k = snprintf(text, sizeof(text), "trotter-esp32 v2 %u Hz wd=%u imu=%d retry=%u/%u",
                     (unsigned)(1000000 / TICK_US), (unsigned)wd_trips, imu_ok,
                     (unsigned)retry_fails, (unsigned)retries);
    send_frame(F_HELLO, (uint8_t *)text, k);
  }
}

void poll_host() {
  while (Serial.available()) {
    uint8_t b = Serial.read();
    if (rx_len == 0 && b != 0xA5) continue;
    if (rx_len == 1 && b != 0x5A) { rx_len = b == 0xA5; continue; }
    rx[rx_len++] = b;
    if (rx_len >= 4 && rx_len == 5 + rx[3]) {
      uint8_t sum = 0;
      for (int i = 2; i < rx_len - 1; i++) sum += rx[i];
      if ((uint8_t)~sum == rx[rx_len - 1]) handle_frame(rx[2], rx + 4, rx[3]);
      rx_len = 0;
    }
  }
}

void tick() {
  uint32_t t_start = micros();
  if (syncw_len) {
    bus_send(syncw, syncw_len);
    syncw_len = 0;
    syncw_count++;
  }
  uint8_t out[120] = {0};
  uint8_t servos[N_SERVOS][STATE_LEN] = {{0}};
  uint8_t mask = servo_sync_read(servos);
  // A servo whose sync-read reply was missing or garbled (seen on knee_right
  // under load: the reply arrives in time but fails the checksum): ask it
  // once more on its own (~0.3 ms).
  for (int i = 0; i < N_SERVOS; i++) {
    if (mask & (1 << i)) continue;
    retries++;
    if (servo_read_one(i + 1, servos[i])) mask |= 1 << i;
    else retry_fails++;
  }
  uint16_t bus_us = micros() - t_start;
  bool ok = imu_read(out + 13);
  uint16_t tick_us = micros() - t_start;
  memcpy(out, &seq, 4);
  memcpy(out + 4, &t_start, 4);
  memcpy(out + 8, &syncw_count, 2);
  memcpy(out + 10, &tick_us, 2);
  out[12] = ok;
  out[27] = mask;
  memcpy(out + 28, servos, sizeof(servos));
  memcpy(out + 118, &bus_us, 2);
  send_frame(F_STATE, out, 120);
  seq++;
}

void setup() {
  Serial.setRxBufferSize(2048);
  Serial.setTxBufferSize(2048);  // a STATE frame never blocks the loop
  Serial.begin(USB_BAUD);
  Serial2.setRxBufferSize(512);
  Serial2.begin(BUS_BAUD, SERIAL_8N1, PIN_RX2, PIN_TX2);
  Serial2.setTimeout(3);  // ms, for readBytes
  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  Wire.setTimeOut(3);
  imu_ok = imu_init();
  next_tick = micros();
}

void loop() {
  poll_host();
  if ((int32_t)(micros() - next_tick) >= 0) {
    next_tick += TICK_US;
    if ((int32_t)(micros() - next_tick) > 0) next_tick = micros() + TICK_US;  // fell behind: skip
    tick();
  } else if (raw_len) {
    raw_transfer(raw_cmd, raw_len);  // between ticks
    raw_len = 0;
  } else {
    delayMicroseconds(50);  // idle: don't hammer Serial.available() (see servo_sync_read)
  }
  if (host_seen && millis() - last_host_ms > WATCHDOG_MS) {
    torque_off_all();
    wd_trips++;
    host_seen = false;  // until the laptop is back
  }
}
