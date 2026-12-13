# Data and model contracts

The sender schedules separate UDP probes every 40 ms. Its two station links share the access point, but the packets need not arrive simultaneously. Each receiver emits a newline-terminated record at 115200 baud.

```text
CSI1,role,boot,sequence,node_us,rssi,channel,flag,queue_dropped,hex_lltf
```

The serial parser validates the role, 128-byte payload and numeric bounds. The host timestamps arrivals. The stored HCS1 frame preserves the receiver clock for diagnostics. Legacy UDP alignment code uses a different clock model.

## Recording lifecycle

A csi-har-serial-v1 JSONL file begins with format, label, group, location and start_us. Each subsequent sample is an array containing event time, sample time, encoded frame and drop counter. The final object contains end_us. Reject a missing terminator or trailing records. Do not concatenate sessions.

## Feature compatibility

Each two-second window advances one second. Both links must contribute at least 40 of 50 slots with no gap longer than four slots. A change of boot ID within a link or disagreement in channel invalidates the window.

| Schema option | Width | Reference behaviour |
|---|---:|---|
| per-subcarrier | 315 | Optional live mean correction |
| phase1 | 26 | Stored median empty profile, skips live calibration |
| ruview | 327 | Same live correction as per-subcarrier |

The default vector contains two 157-value blocks followed by one correlation. RuView appends 12 values. If the order, units or preprocessing change, introduce a new schema and add a shape and replay test. Offline filtered CSV estimators have a different input contract.

The web server delegates to the same training and prediction modules as the CLI. Run `python -m har train --help` for arguments. The holdout metrics describe the pre-refit estimator. Preserve the split and raw data for reproduction.
