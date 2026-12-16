import http from "k6/http";
import exec from "k6/execution";
import { Counter, Rate, Trend } from "k6/metrics";

const stages = {
  warm: { rate: 80, seconds: Number(__ENV.WARM_SECONDS || 15), allocated: 24, max: 72 },
  r400: { rate: 400, seconds: Number(__ENV.STEADY_SECONDS || 300), allocated: 120, max: 600 },
  r800: { rate: 800, seconds: Number(__ENV.PEAK_SECONDS || 300), allocated: 240, max: 800 },
};
const pad = 4;
const results = {};
const scenarios = {};
const thresholds = {};
let start = 0;
for (const [name, stage] of Object.entries(stages)) {
  results[name] = {
    sent: new Counter(name + "_sent"),
    ok: new Counter(name + "_http_200"),
    httpError: new Counter(name + "_http_non_200"),
    transport: new Counter(name + "_transport_error"),
    failures: new Rate(name + "_failures"),
    p: new Trend(name + "_successful_http_duration", true),
    wall: new Trend(name + "_successful_wall_duration", true),
  };
  scenarios[name] = {
    executor: "constant-arrival-rate",
    rate: stage.rate,
    timeUnit: "1s",
    duration: `${stage.seconds}s`,
    startTime: `${start}s`,
    preAllocatedVUs: stage.allocated,
    maxVUs: stage.max,
    gracefulStop: `${pad}s`,
  };
  thresholds[`dropped_iterations{scenario:${name}}`] = ["count>=0"];
  start += stage.seconds + pad;
}
export const options = {
  scenarios,
  thresholds,
  discardResponseBodies: true,
  summaryTrendStats: ["avg", "min", "med", "p(95)", "p(99)", "max", "count"],
};

const cases = [
  "La démarche a été rapide. J’ai reçu le document sans retourner au guichet.",
  "Je n’arrive pas à sélectionner mon établissement et la page affiche une erreur.",
  "Je voudrais connaître le délai habituel et les pièces nécessaires pour cette démarche.",
  "Le paiement s’est bien passé, mais le site ne me permet pas de télécharger le reçu.",
  "Le formulaire était clair et le dossier était prêt à la date annoncée.",
  "Le code de vérification n’arrive toujours pas. Je ne peux pas terminer ma demande.",
];

export default function () {
  const name = exec.scenario.name;
  const position = exec.scenario.iterationInTest;
  const m = results[name];
  m.sent.add(1);
  const start = Date.now();
  const response = http.post(
    __ENV.API_URL + "/predict",
    JSON.stringify({ id_avis: `BENCH-${name}-${position}`, text: cases[position % cases.length] }),
    { headers: { "Content-Type": "application/json" }, timeout: "3s" }
  );
  const ok = response.status === 200;
  m.ok.add(ok ? 1 : 0);
  m.httpError.add(response.status > 0 && !ok ? 1 : 0);
  m.transport.add(response.status === 0 ? 1 : 0);
  m.failures.add(!ok);
  if (ok) {
    m.p.add(response.timings.duration);
    m.wall.add(Date.now() - start);
  }
}

export function handleSummary(data) {
  function values(name) {
    return data.metrics[name]?.values || {};
  }
  const phases = {};
  for (const [name, stage] of Object.entries(stages)) {
    const sent = values(name + "_sent").count || 0;
    const ok = values(name + "_http_200").count || 0;
    const dropped = values(`dropped_iterations{scenario:${name}}`).count || 0;
    phases[name] = {
      target_rps: stage.rate,
      seconds: stage.seconds,
      scheduled: stage.rate * stage.seconds,
      sent,
      http_200: ok,
      http_non_200: values(name + "_http_non_200").count || 0,
      transport_errors: values(name + "_transport_error").count || 0,
      dropped,
      scheduled_without_accounting: stage.rate * stage.seconds - sent - dropped,
      started_without_result: sent - ok - (values(name + "_http_non_200").count || 0)
        - (values(name + "_transport_error").count || 0),
      http_200_per_s: ok / stage.seconds,
      sent_per_s: sent / stage.seconds,
      k6_request_failure_rate: values(name + "_failures").rate ?? null,
      successful_http_duration_ms: values(name + "_successful_http_duration"),
      successful_wall_duration_ms: values(name + "_successful_wall_duration"),
      allocated_vus: stage.allocated,
      max_vus: stage.max,
    };
  }
  return { [__ENV.SUMMARY_PATH]: JSON.stringify({ phases }, null, 2) + "\n" };
}
