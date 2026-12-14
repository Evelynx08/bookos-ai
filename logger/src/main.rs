// BookOS battery logger
// Samples battery + system context every 30s into SQLite.
// Captures features needed for downstream ML inference.

use chrono::{Datelike, Local, Timelike};
use rusqlite::{params, Connection};
use std::{fs, path::PathBuf, thread, time::Duration};
use sysinfo::System; // sysinfo 0.30: traits CpuExt/SystemExt eliminados (métodos inherentes)

const DB_PATH: &str = "/var/lib/bookos-ai/battery.db";
const SAMPLE_SECS: u64 = 30;
const PSU_PATH: &str = "/sys/class/power_supply";

struct Sample {
    ts: i64,
    dow: u8,
    hour: u8,
    minute: u8,
    level: i32,
    status: String,
    power_uw: i64,
    voltage_uv: i64,
    energy_uwh: i64,
    cpu_pct: f32,
    cpu_temp_c: f32,
    mem_used_pct: f32,
    load_1: f32,
    brightness_pct: f32,
    on_ac: u8,
}

fn read_num(p: &PathBuf) -> Option<i64> {
    fs::read_to_string(p).ok()?.trim().parse().ok()
}

fn read_str(p: &PathBuf) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn find_battery() -> Option<PathBuf> {
    for entry in fs::read_dir(PSU_PATH).ok()?.flatten() {
        let p = entry.path();
        if let Some(t) = read_str(&p.join("type")) {
            if t == "Battery" {
                return Some(p);
            }
        }
    }
    None
}

fn find_ac() -> u8 {
    let Ok(entries) = fs::read_dir(PSU_PATH) else { return 0 };
    for entry in entries.flatten() {
        let p = entry.path();
        if read_str(&p.join("type")).as_deref() == Some("Mains") {
            return read_num(&p.join("online")).unwrap_or(0) as u8;
        }
    }
    0
}

fn read_brightness() -> f32 {
    let Ok(entries) = fs::read_dir("/sys/class/backlight") else { return -1.0 };
    for entry in entries.flatten() {
        let p = entry.path();
        let cur = read_num(&p.join("brightness"));
        let max = read_num(&p.join("max_brightness"));
        if let (Some(c), Some(m)) = (cur, max) {
            if m > 0 {
                return (c as f32 / m as f32) * 100.0;
            }
        }
    }
    -1.0
}

fn read_cpu_temp() -> f32 {
    // Try thermal zones first.
    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(t) = read_str(&p.join("type")) {
                if t.contains("x86_pkg") || t.contains("coretemp") || t == "cpu-thermal" {
                    if let Some(v) = read_num(&p.join("temp")) {
                        return v as f32 / 1000.0;
                    }
                }
            }
        }
    }
    -1.0
}

fn read_load1() -> f32 {
    fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().map(|x| x.to_string()))
        .and_then(|x| x.parse().ok())
        .unwrap_or(-1.0)
}

fn sample(sys: &mut System, batt: &PathBuf) -> Option<Sample> {
    sys.refresh_cpu();
    sys.refresh_memory();

    let now = Local::now();
    let level = read_num(&batt.join("capacity"))? as i32;
    let status = read_str(&batt.join("status")).unwrap_or_else(|| "Unknown".into());
    // power_now sometimes absent; fall back to current * voltage.
    let power_uw = read_num(&batt.join("power_now")).unwrap_or_else(|| {
        let i = read_num(&batt.join("current_now")).unwrap_or(0);
        let v = read_num(&batt.join("voltage_now")).unwrap_or(0);
        (i.abs() as i128 * v as i128 / 1_000_000) as i64
    });
    let voltage_uv = read_num(&batt.join("voltage_now")).unwrap_or(0);
    let energy_uwh = read_num(&batt.join("energy_now"))
        .or_else(|| read_num(&batt.join("charge_now")))
        .unwrap_or(0);

    let cpu_pct = sys.global_cpu_info().cpu_usage();
    let mem_used_pct = if sys.total_memory() > 0 {
        (sys.used_memory() as f32 / sys.total_memory() as f32) * 100.0
    } else {
        -1.0
    };

    Some(Sample {
        ts: now.timestamp(),
        dow: now.weekday().num_days_from_monday() as u8,
        hour: now.hour() as u8,
        minute: now.minute() as u8,
        level,
        status,
        power_uw,
        voltage_uv,
        energy_uwh,
        cpu_pct,
        cpu_temp_c: read_cpu_temp(),
        mem_used_pct,
        load_1: read_load1(),
        brightness_pct: read_brightness(),
        on_ac: find_ac(),
    })
}

fn init_db() -> rusqlite::Result<Connection> {
    if let Some(parent) = std::path::Path::new(DB_PATH).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let conn = Connection::open(DB_PATH)?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA synchronous=NORMAL;
         CREATE TABLE IF NOT EXISTS samples (
            ts INTEGER PRIMARY KEY,
            dow INTEGER, hour INTEGER, minute INTEGER,
            level INTEGER, status TEXT,
            power_uw INTEGER, voltage_uv INTEGER, energy_uwh INTEGER,
            cpu_pct REAL, cpu_temp_c REAL, mem_used_pct REAL,
            load_1 REAL, brightness_pct REAL, on_ac INTEGER
         );
         CREATE INDEX IF NOT EXISTS idx_status_ts ON samples(status, ts);",
    )?;
    Ok(conn)
}

fn insert(conn: &Connection, s: &Sample) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        params![
            s.ts, s.dow, s.hour, s.minute, s.level, s.status,
            s.power_uw, s.voltage_uv, s.energy_uwh,
            s.cpu_pct, s.cpu_temp_c, s.mem_used_pct,
            s.load_1, s.brightness_pct, s.on_ac
        ],
    )?;
    Ok(())
}

fn main() {
    let conn = init_db().expect("db init");
    let batt = find_battery().expect("no battery found under /sys/class/power_supply");
    let mut sys = System::new();
    // First CPU read returns 0; warm up.
    sys.refresh_cpu();
    thread::sleep(Duration::from_millis(250));

    loop {
        if let Some(s) = sample(&mut sys, &batt) {
            if let Err(e) = insert(&conn, &s) {
                eprintln!("insert error: {e}");
            }
        }
        thread::sleep(Duration::from_secs(SAMPLE_SECS));
    }
}
