import serial
import csv
import time
import os

# --- CONFIGURATION ---
SERIAL_PORT = 'COM3'
BAUD_RATE = 115200
SAMPLES_PER_DISTANCE = 200

# Distances to measure, in metres
DISTANCES = [0, 5, 10, 15, 20, 25, 30]

OUTPUT_FILE = 'rssi_datasetNEW.csv'

print("--- RSSI Data Collector Initialized ---")
print(f"Connecting to ESP32 on {SERIAL_PORT}...")

try:
    ser = serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=1
    )
    time.sleep(2)

except serial.SerialException as e:
    print(f"Could not connect to {SERIAL_PORT}: {e}")
    raise SystemExit

# Check whether the CSV already exists and has content
file_exists = (
    os.path.exists(OUTPUT_FILE)
    and os.path.getsize(OUTPUT_FILE) > 0
)

try:
    with open(OUTPUT_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)

        # Add headers only for a new or empty file
        if not file_exists:
            writer.writerow(['Distance', 'RSSI'])

        for distance in DISTANCES:

            print(f"\n--- Distance: {distance} metres ---")
            input(
                f"Position the beacon at {distance} m, "
                "then press Enter to begin..."
            )

            print(
                f"Preparing to collect "
                f"{SAMPLES_PER_DISTANCE} samples..."
            )

            # Countdown
            for i in range(3, 0, -1):
                print(f"Starting in {i}...")
                time.sleep(1)

            # Discard readings already waiting in the buffer
            ser.reset_input_buffer()

            print("Recording RSSI. Hold the beacon steady...")

            count = 0

            while count < SAMPLES_PER_DISTANCE:

                line = ser.readline().decode(
                    'utf-8',
                    errors='ignore'
                ).strip()

                if not line:
                    continue

                try:
                    rssi = int(line)

                    # Optional sanity check for typical BLE RSSI
                    if not -127 <= rssi <= 0:
                        continue

                    writer.writerow([distance, rssi])
                    count += 1

                    # Save progress to disk
                    if count % 50 == 0:
                        file.flush()
                        print(
                            f"Captured {count}/"
                            f"{SAMPLES_PER_DISTANCE} samples"
                        )

                except ValueError:
                    # Ignore non-integer serial messages
                    continue

            file.flush()

            print(
                f"Completed {distance} m: "
                f"{count} RSSI samples saved."
            )

        print("\nAll distances completed!")
        print(f"Dataset saved to: {OUTPUT_FILE}")

finally:
    ser.close()
    print("Serial connection closed.")
