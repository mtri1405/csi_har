# Operating the testbed

## Install the firmware

Use an ESP-IDF 6.1 terminal targeting ESP32. Replace the three example ports with those assigned by the host. Close serial monitors before starting the application.

```powershell
idf.py -C firmware/sender -p COM4 flash
idf.py -C firmware/rx1 -p COM5 flash
idf.py -C firmware/rx2 -p COM6 flash
```

Keep the sender powered. Both receivers need a USB data connection. RX1 uses 192.168.4.2 and RX2 uses 192.168.4.3. The sender uses 192.168.4.1 on channel 6. Verify both counters advance in **Bắt đầu quan sát**. Stop observation before recording.

## Collect an independent session

Record board positions, antenna orientation, room, participant code and date separately. Obtain consent before recording. Keep bystanders outside the sensing area. Include an empty-room session in each collection block. Vary the order of activities and repeat each zone with matched postures. The label field applies to the entire recording.

```powershell
python -m har record --rx1 COM5 --rx2 COM6 --label standing --location middle --seconds 30 --output data/sessions/serial/standing-middle-01.jsonl
```

Use a fresh filename each time. Create the output directory first if needed. For empty recordings omit the location. Train on the dashboard under **Huấn luyện**. Load only trusted Joblib files. A saved estimator has already seen the evaluation sessions during its final fit.

## Diagnose a failed run

| Observation | Check |
|---|---|
| Wrong role on a port | Compare the CSI1 prefix and role with the assigned board. Correct the mapping. |
| One counter stays at zero | Check USB data support, port ownership, power and the station association log. |
| Frames arrive but no windows survive | Inspect long gaps, restarts and channel changes on both links. |
| Calibration fails | Check that both links deliver valid windows during the full interval. |
| Predictions shift after moving boards | Repeat empty-room observations and evaluate fresh labelled sessions. |

Stop the service after the experiment. LAN mode exposes recording and training controls to reachable clients. Keep recordings and models in access-controlled storage.
