// BookOS battery prediction daemon.
// Loads ONNX models once, exposes prediction over D-Bus:
//   bus name  : org.bookos.BatteryAI
//   path      : /org/bookos/BatteryAI
//   interface : org.bookos.BatteryAI
//   methods   : Predict() -> (i32 median, i32 p10, i32 p90, f64 confidence)
//               PredictDetailed() -> JSON string
//
// Features must match trainer/dataset.py FEATURES order exactly. The model
// metadata file is the source of truth and is loaded at startup.

use anyhow::{anyhow, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::Mutex;
use zbus::{interface, ConnectionBuilder};

const MODEL_DIR: &str = "/var/lib/bookos-ai";
const DB_PATH:   &str = "/var/lib/bookos-ai/battery.db";
const TARGET_LEVEL: f32 = 10.0;

#[derive(Deserialize)]
struct Meta {
    features: Vec<String>,
    version: u32,
}

#[derive(Serialize)]
struct Detailed {
    median_min: i32,
    p10_min: i32,
    p90_min: i32,
    physics_min: i32,
    on_ac: bool,
    level: i32,
    model_version: u32,
}

struct Models {
    median: Session,
    p10: Session,
    p90: Session,
    feature_order: Vec<String>,
    version: u32,
}

impl Models {
    fn load() -> Result<Self> {
        let meta: Meta = serde_json::from_str(
            &std::fs::read_to_string(format!("{MODEL_DIR}/model_meta.json"))
                .context("read model_meta.json")?,
        )?;
        // ort::Error no es Send+Sync → convertir a anyhow por texto
        let load = |name: &str| -> Result<Session> {
            let build = || -> std::result::Result<Session, ort::Error> {
                Session::builder()?
                    .with_optimization_level(GraphOptimizationLevel::Level3)?
                    .with_intra_threads(1)?
                    .commit_from_file(format!("{MODEL_DIR}/{name}.onnx"))
            };
            build().map_err(|e| anyhow!("onnx {name}: {e}"))
        };
        Ok(Self {
            median: load("model_median")?,
            p10: load("model_p10")?,
            p90: load("model_p90")?,
            feature_order: meta.features,
            version: meta.version,
        })
    }
}

fn latest_row(conn: &Connection) -> Result<HashMap<String, f64>> {
    let mut stmt = conn.prepare(
        "SELECT * FROM samples ORDER BY ts DESC LIMIT 1",
    )?;
    let cols: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
    let mut rows = stmt.query([])?;
    let row = rows.next()?.ok_or_else(|| anyhow!("no samples yet"))?;
    let mut m = HashMap::new();
    for (i, c) in cols.iter().enumerate() {
        let v: f64 = row.get::<_, Option<f64>>(i)?.unwrap_or(f64::NAN);
        m.insert(c.clone(), v);
    }
    Ok(m)
}

/// Compute derived features the trainer adds in Python.
/// Rolling/window features default to current values when history unavailable;
/// the daemon could query the DB for true windows — kept simple here.
fn build_feature_vector(row: &HashMap<String, f64>, order: &[String]) -> Vec<f32> {
    let h = row.get("hour").copied().unwrap_or(0.0)
        + row.get("minute").copied().unwrap_or(0.0) / 60.0;
    let dow = row.get("dow").copied().unwrap_or(0.0);
    let hs = (2.0 * std::f64::consts::PI * h / 24.0).sin();
    let hc = (2.0 * std::f64::consts::PI * h / 24.0).cos();
    let ds = (2.0 * std::f64::consts::PI * dow / 7.0).sin();
    let dc = (2.0 * std::f64::consts::PI * dow / 7.0).cos();

    order.iter().map(|name| {
        let v = match name.as_str() {
            "hour_sin" => hs, "hour_cos" => hc,
            "dow_sin"  => ds, "dow_cos"  => dc,
            // Window features: fall back to instantaneous value; the inference
            // service can be extended to compute true rolling stats from DB.
            s if s.ends_with("m") => {
                let base = s.rsplitn(3, '_').nth(2).unwrap_or(s);
                row.get(base).copied().unwrap_or(0.0)
            }
            other => row.get(other).copied().unwrap_or(0.0),
        };
        v as f32
    }).collect()
}

fn physics_minutes(row: &HashMap<String, f64>) -> f32 {
    let level  = row.get("level").copied().unwrap_or(0.0).max(1.0);
    let power  = row.get("power_uw").copied().unwrap_or(0.0).max(1.0);
    let energy = row.get("energy_uwh").copied().unwrap_or(0.0);
    let usable = energy * (1.0 - TARGET_LEVEL as f64 / level).max(0.0);
    let min = usable / power * 60.0;
    if !min.is_finite() || min <= 0.0 {
        ((level - TARGET_LEVEL as f64).max(0.0)) as f32
    } else {
        min.clamp(0.0, 24.0 * 60.0) as f32
    }
}

fn predict_one(sess: &mut Session, x: &[f32]) -> Result<f32> {
    let go = |s: &mut Session| -> std::result::Result<f32, ort::Error> {
        let value = Tensor::from_array(([1usize, x.len()], x.to_vec().into_boxed_slice()))?;
        let outputs = s.run(ort::inputs!["input" => value])?;
        let (_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data[0])
    };
    go(sess).map_err(|e| anyhow!("inferencia: {e}"))
}

struct Service {
    // None = aún no hay modelo entrenado → se sirve solo la física.
    // Se recarga en caliente cuando el trainer escribe un model_meta.json nuevo.
    models: Arc<Mutex<Option<Models>>>,
    meta_mtime: Arc<Mutex<Option<std::time::SystemTime>>>,
    conn: Arc<Mutex<Connection>>,
}

fn meta_mtime() -> Option<std::time::SystemTime> {
    std::fs::metadata(format!("{MODEL_DIR}/model_meta.json"))
        .and_then(|m| m.modified())
        .ok()
}

#[interface(name = "org.bookos.BatteryAI")]
impl Service {
    async fn predict(&self) -> zbus::fdo::Result<(i32, i32, i32, f64)> {
        self.do_predict()
            .await
            .map(|d| (d.median_min, d.p10_min, d.p90_min,
                      // crude confidence: narrower interval => higher conf
                      (1.0 / (1.0 + (d.p90_min - d.p10_min) as f64 / 30.0)).clamp(0.0, 1.0)))
            .map_err(|e| zbus::fdo::Error::Failed(e.to_string()))
    }

    async fn predict_detailed(&self) -> zbus::fdo::Result<String> {
        let d = self.do_predict().await
            .map_err(|e| zbus::fdo::Error::Failed(e.to_string()))?;
        serde_json::to_string(&d)
            .map_err(|e| zbus::fdo::Error::Failed(e.to_string()))
    }
}

impl Service {
    /// Recarga los modelos si el trainer escribió un model_meta.json nuevo.
    async fn maybe_reload(&self) {
        let current = meta_mtime();
        let mut last = self.meta_mtime.lock().await;
        if current == *last {
            return;
        }
        *last = current;
        let loaded = if current.is_some() {
            match Models::load() {
                Ok(m) => {
                    eprintln!("modelo v{} cargado", m.version);
                    Some(m)
                }
                Err(e) => {
                    eprintln!("modelo ilegible ({e}); sigo con física");
                    None
                }
            }
        } else {
            None
        };
        *self.models.lock().await = loaded;
    }

    async fn do_predict(&self) -> Result<Detailed> {
        self.maybe_reload().await;
        let conn = self.conn.lock().await;
        let row = latest_row(&conn)?;
        drop(conn);

        let on_ac = row.get("on_ac").copied().unwrap_or(0.0) >= 0.5;
        let level = row.get("level").copied().unwrap_or(0.0) as i32;
        let phys = physics_minutes(&row);

        let mut models = self.models.lock().await;
        // Sin modelo (instalación nueva) o con modelo roto: física pura, con
        // banda ancha alrededor (±25%) para que la confianza salga baja.
        let (median, lo, hi, version) = match models.as_mut() {
            Some(m) => {
                let x = build_feature_vector(&row, &m.feature_order);
                let ver = m.version;
                match (predict_one(&mut m.median, &x), predict_one(&mut m.p10, &x), predict_one(&mut m.p90, &x)) {
                    (Ok(r_med), Ok(r_lo), Ok(r_hi)) =>
                        (phys + r_med, phys + r_lo, phys + r_hi, ver),
                    _ => (phys, phys * 0.75, phys * 1.25, 0),
                }
            }
            None => (phys, phys * 0.75, phys * 1.25, 0),
        };

        Ok(Detailed {
            median_min: median.round().max(0.0) as i32,
            p10_min:    lo.round().max(0.0) as i32,
            p90_min:    hi.round().max(0.0) as i32,
            physics_min: phys.round() as i32,
            on_ac,
            level,
            model_version: version,
        })
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    // Arranca SIEMPRE, con o sin modelo: la física cubre la instalación nueva
    // y maybe_reload() adopta el modelo cuando el trainer lo publique.
    let conn = Arc::new(Mutex::new(Connection::open(DB_PATH)?));
    let svc = Service {
        models: Arc::new(Mutex::new(None)),
        meta_mtime: Arc::new(Mutex::new(None)),
        conn,
    };
    let _conn = ConnectionBuilder::system()?
        .name("org.bookos.BatteryAI")?
        .serve_at("/org/bookos/BatteryAI", svc)?
        .build()
        .await?;
    eprintln!("bookos-battery-predict ready on system bus");
    std::future::pending::<()>().await;
    Ok(())
}
