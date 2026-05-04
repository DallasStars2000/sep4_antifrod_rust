use actix_files::Files;
use actix_web::{get, post, web, App, HttpResponse, HttpServer, Responder};
use rand_distr::{Distribution, StandardNormal};
use rand::Rng;
use serde::Serialize;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Serialize, Clone)]
struct Payment {
    id: i32,
    time: String,
    timestamp: i64,
    amount: f64,
    baseline: f64,
    velocityScore: f64,
    ruleScore: f64,
    mlProbability: f64,
    llr: f64,
    cusum: f64,
    decision: String,
    isFraud: bool,
    attackMode: bool,
    is_tau: bool,
}

#[derive(Clone)]
struct AppState {
    inner: Arc<Mutex<EngineState>>,
}

struct EngineState {
    payments: Vec<Payment>,
    id: i32,
    baseline: f64,
    cusum: f64,
    attack_mode: bool,
    attack_remaining: i32,
    tau_detected: bool,
}

const ALPHA: f64 = 0.06;
const NORMAL_SIGMA: f64 = 20.0;
const FRAUD_SHIFT: f64 = 60.0;
const VELOCITY_WINDOW_SEC: i64 = 15;

const STEP_UP_THRESHOLD: f64 = 2.0;
const REVIEW_THRESHOLD: f64 = 4.5;
const DECLINE_THRESHOLD: f64 = 8.0;

const MAX_PAYMENTS_HISTORY: usize = 140;

fn foo(rng: &mut impl rand::Rng) {
    // Просто сэмплируем f64 из распределения:
    let z: f64 = StandardNormal.sample(rng);
    // дальше используем z
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn safe_logit(p: f64) -> f64 {
    let eps = 1e-6;
    let p = p.max(eps).min(1.0 - eps);
    (p / (1.0 - p)).ln()
}

fn now_unix() -> i64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    dur.as_secs() as i64
}

fn format_hms() -> String {
    use chrono::Local;
    Local::now().format("%H:%M:%S").to_string()
}

impl EngineState {
    fn new() -> Self {
        Self {
            payments: Vec::new(),
            id: 0,
            baseline: 100.0,
            cusum: 0.0,
            attack_mode: false,
            attack_remaining: 0,
            tau_detected: false,
        }
    }

    fn velocity_score(&self, now: i64) -> f64 {
        let mut count = 0;
        for p in &self.payments {
            if now - p.timestamp <= VELOCITY_WINDOW_SEC {
                count += 1;
            }
        }
        if count <= 3 {
            0.0
        } else {
            ((count - 3) as f64).ln_1p()
        }
    }

    fn rule_score(&self, is_attack: bool, rng: &mut impl Rng) -> f64 {
        if is_attack && rng.gen::<f64>() < 0.25 {
            return 1.2;
        }
        if rng.gen::<f64>() < 0.04 {
            return 1.0;
        }
        0.0
    }

    fn ml_score(amount_z: f64, velocity: f64, rule: f64) -> f64 {
        let raw = -3.0 + 0.85 * amount_z + 1.10 * velocity + 0.90 * rule;
        sigmoid(raw)
    }

    fn decision_by_cusum(s: f64) -> String {
        if s > DECLINE_THRESHOLD {
            "DECLINE".to_string()
        } else if s > REVIEW_THRESHOLD {
            "REVIEW".to_string()
        } else if s > STEP_UP_THRESHOLD {
            "STEP_UP_AUTH".to_string()
        } else {
            "APPROVE".to_string()
        }
    }

    fn maybe_start_attack(&mut self, rng: &mut impl Rng) {
        if self.attack_mode {
            return;
        }
        if rng.gen::<f64>() < 0.08 {
            self.attack_mode = true;
            self.attack_remaining = 8 + rng.gen_range(0..8);
            self.tau_detected = false;
        }
    }

    fn generate_payment(&mut self, rng: &mut impl Rng) -> Payment {
        self.id += 1;
        let now = now_unix();

        self.maybe_start_attack(rng);

        let is_attack = self.attack_mode;
        let is_fraud = is_attack;

        // baseline + Normal(0, NORMAL_SIGMA)
        let z: f64 = StandardNormal.sample(rng);
        let mut amount = self.baseline + NORMAL_SIGMA * z;
        if amount < 1.0 {
            amount = 1.0;
        }

        if is_attack {
            let mut step = (16 - self.attack_remaining) as f64;
            if step < 0.0 {
                step = 0.0;
            }
            amount += FRAUD_SHIFT + step * 12.0 + rng.gen::<f64>() * 35.0;
        }

        let amount_z = (amount - self.baseline).abs() / NORMAL_SIGMA;
        let vel = self.velocity_score(now);
        let rule = self.rule_score(is_attack, rng);

        let p_fraud = Self::ml_score(amount_z, vel, rule);
        let llr = safe_logit(p_fraud);

        let old_cusum = self.cusum;
        self.cusum = (self.cusum + llr).max(0.0);

        let decision = Self::decision_by_cusum(self.cusum);

        let mut is_tau = false;
        if is_attack && !self.tau_detected && old_cusum <= STEP_UP_THRESHOLD && self.cusum > STEP_UP_THRESHOLD {
            is_tau = true;
            self.tau_detected = true;
        }

        let p = Payment {
            id: self.id,
            time: format_hms(),
            timestamp: now,
            amount,
            baseline: self.baseline,
            velocityScore: vel,
            ruleScore: rule,
            mlProbability: p_fraud,
            llr,
            cusum: self.cusum,
            decision: decision.clone(),
            isFraud: is_fraud,
            attackMode: is_attack,
            is_tau: is_tau,
        };

        if decision == "APPROVE" {
            self.baseline = (1.0 - ALPHA) * self.baseline + ALPHA * amount;
        }

        self.payments.push(p.clone());
        if self.payments.len() > MAX_PAYMENTS_HISTORY {
            let to_skip = self.payments.len() - MAX_PAYMENTS_HISTORY;
            self.payments.drain(0..to_skip);
        }

        if self.attack_mode {
            self.attack_remaining -= 1;
            if self.attack_remaining <= 0 {
                self.attack_mode = false;
            }
        }

        p
    }

    fn seed_initial(&mut self, count: usize) {
        let mut rng = rand::thread_rng();
        for _ in 0..count {
            self.generate_payment(&mut rng);
        }
    }
}

#[get("/api/payments")]
async fn api_payments(data: web::Data<AppState>) -> impl Responder {
    let state = data.inner.lock().unwrap();
    HttpResponse::Ok().json(&state.payments)
}

#[get("/api/next")]
async fn api_next_get(data: web::Data<AppState>) -> impl Responder {
    generate_next(data).await
}

#[post("/api/next")]
async fn api_next_post(data: web::Data<AppState>) -> impl Responder {
    generate_next(data).await
}

async fn generate_next(data: web::Data<AppState>) -> impl Responder {
    let mut state = data.inner.lock().unwrap();
    let mut rng = rand::thread_rng();
    let payment = state.generate_payment(&mut rng);
    HttpResponse::Ok().json(payment)
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    env_logger::init();

    let mut engine = EngineState::new();
    engine.seed_initial(20);

    let app_state = AppState {
        inner: Arc::new(Mutex::new(engine)),
    };

    println!("Dashboard started:");
    println!("http://localhost:8080");

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(app_state.clone()))
            .service(api_payments)
            .service(api_next_get)
            .service(api_next_post)
            // раздаём ./static как корень
            .service(Files::new("/", "./static").index_file("index.html"))
    })
        .bind(("0.0.0.0", 8080))?
        .run()
        .await
}
