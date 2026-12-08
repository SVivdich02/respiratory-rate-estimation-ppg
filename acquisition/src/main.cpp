// =============================================================================
// MAX30102 interrupt + high-priority task (Core 0); MPU6050 interrupt + high-priority task (Core 1);
//
// Board: ESP32-S3-DevKitC-1
//        MAX30102 SDA -> GPIO18, SCL -> GPIO10, INT -> GPIO11
//        MPU6050  SDA -> GPIO42, SCL -> GPIO39, INT -> GPIO40
//
// Idea: The MAX30102 sensor interrupts when new PPG data is ready, which wakes a FreeRTOS task (Core 0).
//   The task reads the MAX30102 over I2C, puts the MAX sample into a queue and sleeps again.
//   The MPU6050 sensor interrupts when new MPU data is ready, which wakes another FreeRTOS task (Core 1).
//   The task reads the MPU6050 over I2C, puts the MPU sample into the same queue and sleeps again.
//   One custom sample contains an event type, a timestamp, and data from one of the sensors.
//   loop() only takes the samples out of the queue and prints them.
// =============================================================================
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include "MAX30105.h"

MAX30105 sensor;
Adafruit_MPU6050 mpu;

constexpr int MAX_INT_PIN = 11;
constexpr int MPU_INT_PIN = 40;

enum EventType : uint8_t {
  EVT_MAX = 0,
  EVT_MPU = 1
};

struct MaxData {
  uint32_t red;
  uint32_t ir;
};

struct MpuData {
  float Ax, Ay, Az;
  float Gx, Gy, Gz;
};

struct SensorEvent {
  EventType type;
  uint32_t tUs;
  union {
    MaxData max;
    MpuData mpu;
  };
};

TaskHandle_t maxTaskHandle = nullptr;
TaskHandle_t mpuTaskHandle = nullptr;
QueueHandle_t eventQueue = nullptr;

// ISR MAX30102
void IRAM_ATTR onMaxDataReady() {
  BaseType_t woken = pdFALSE;
  vTaskNotifyGiveFromISR(maxTaskHandle, &woken);
  portYIELD_FROM_ISR(woken);
}

// ISR MPU6050
void IRAM_ATTR onMpuDataReady() {
  BaseType_t woken = pdFALSE;
  vTaskNotifyGiveFromISR(mpuTaskHandle, &woken);
  portYIELD_FROM_ISR(woken);
}

// High-priority task for the MAX30102 sensor (Core 0)
void maxTask(void *) {
  while (true) {
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));

    sensor.getINT1(); // reset the INT flag
    sensor.check();

    while (sensor.available()) {
      SensorEvent ev;
      ev.type = EVT_MAX;
      ev.tUs = micros();
      ev.max.red = sensor.getFIFORed();
      ev.max.ir = sensor.getFIFOIR();

      sensor.nextSample();
      xQueueSend(eventQueue, &ev, 0);
    }
  }
}

// High-priority task for the MPU6050 sensor (Core 1)
void mpuTask(void *) {
  while (true) {
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));

    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp); // reading will automatically reset the INT flag

    SensorEvent ev;
    ev.type = EVT_MPU;
    ev.tUs = micros();
    ev.mpu.Ax = a.acceleration.x;
    ev.mpu.Ay = a.acceleration.y;
    ev.mpu.Az = a.acceleration.z;
    ev.mpu.Gx = g.gyro.x;
    ev.mpu.Gy = g.gyro.y;
    ev.mpu.Gz = g.gyro.z;

    xQueueSend(eventQueue, &ev, 0);
  }
}

// enable DATA_RDY interrupt for MPU6050
void enableMpuDataReadyInterrupt() {
  // INT_PIN_CFG (0x37): reset the INT flag on any read (bit 4 = 0x10)
  Wire1.beginTransmission(0x68);
  Wire1.write(0x37);
  Wire1.write(0x10);
  Wire1.endTransmission();

  // INT_ENABLE (0x38): enable DATA_RDY_EN (bit 0 = 0x01)
  // Generates an interrupt whenever new measurements are written to the data registers
  Wire1.beginTransmission(0x68);
  Wire1.write(0x38);
  Wire1.write(0x01);
  Wire1.endTransmission();
}

void setup() {
  Serial.begin(921600);

  Wire.begin(18, 10);  // MAX30102
  Wire1.begin(42, 39); // MPU6050

  while (!sensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("# ERROR: MAX30102 not found");
    delay(2000);
  }

  while (!mpu.begin(0x68, &Wire1)) {
    Serial.println("# ERROR: MPU6050 not found");
    delay(2000);
  }

  // MPU6050 setup (approximately 100 Hz: 1000 / (1 + 9) = 100 Hz)
  mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
  mpu.setSampleRateDivisor(9);
  enableMpuDataReadyInterrupt();

  // MAX30102 setup
  // Arguments: LED brightness (0x24 = 7.2 mA),
  //   averaging (4), LED mode (2 = red + infrared), sample rate (400 per s),
  //   pulse width (411 us = 18 bit), ADC range (4096).
  //   400 samples/s averaged by 4 gives 100 samples/s.
  sensor.setup(0x24, 4, 2, 400, 411, 4096);
  sensor.clearFIFO();
  sensor.getINT1();
  sensor.getINT2();
  sensor.enableDATARDY();

  pinMode(MAX_INT_PIN, INPUT);
  pinMode(MPU_INT_PIN, INPUT);

  // One queue for all types of events
  eventQueue = xQueueCreate(512, sizeof(SensorEvent));

  // MAX30102 task -> Core 0
  xTaskCreatePinnedToCore(
    maxTask,
    "maxTask",
    4096,
    nullptr,
    configMAX_PRIORITIES - 1,
    &maxTaskHandle,
    0
  );

  // MPU6050 task -> Core 1
  xTaskCreatePinnedToCore(
    mpuTask,
    "mpuTask",
    4096,
    nullptr,
    configMAX_PRIORITIES - 1,
    &mpuTaskHandle,
    1
  );

  // Enable hardware interrupts
  attachInterrupt(digitalPinToInterrupt(MAX_INT_PIN), onMaxDataReady, FALLING);
  attachInterrupt(digitalPinToInterrupt(MPU_INT_PIN), onMpuDataReady, RISING);

  // Running tasks if data appeared during setup
  xTaskNotifyGive(maxTaskHandle);
  xTaskNotifyGive(mpuTaskHandle);
}

// The time of the last data reading
// This is needed to calculate the time delta between measurements to detect lost measurements
uint32_t lastMaxUs = 0;
uint32_t lastMpuUs = 0;

// Pulls events from the queue and sends them to Serial (Core 1)
void loop() {
  SensorEvent ev;

  if (xQueueReceive(eventQueue, &ev, portMAX_DELAY) == pdTRUE) {
    if (ev.type == EVT_MAX) {
      uint32_t dt = ev.tUs - lastMaxUs;
      lastMaxUs = ev.tUs;

      Serial.printf(
        ">max_t_ms:%.3f|np\n>red:%lu\n>ir:%lu\n>max_dt_us:%lu\n",
        ev.tUs / 1000.0,
        (unsigned long)ev.max.red,
        (unsigned long)ev.max.ir,
        (unsigned long)dt
      );
    } else if (ev.type == EVT_MPU) {
      uint32_t dt = ev.tUs - lastMpuUs;
      lastMpuUs = ev.tUs;

      Serial.printf(
        ">mpu_t_ms:%.3f|np\n>a_x:%.3f\n>a_y:%.3f\n>a_z:%.3f\n>g_x:%.3f\n>g_y:%.3f\n>g_z:%.3f\n>mpu_dt_us:%lu\n",
        ev.tUs / 1000.0,
        ev.mpu.Ax,
        ev.mpu.Ay,
        ev.mpu.Az,
        ev.mpu.Gx,
        ev.mpu.Gy,
        ev.mpu.Gz,
        (unsigned long)dt
      );
    }
  }
}
