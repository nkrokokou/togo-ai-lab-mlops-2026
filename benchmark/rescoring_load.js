import http from "k6/http";
import exec from "k6/execution";
import { sleep } from "k6";
import { Counter, Trend } from "k6/metrics";

const seconds = Number(__ENV.STEADY_SECONDS || 300);
const minimumSeconds = Number(__ENV.MINIMUM_SECONDS || 300);
const cases = [
  "La démarche a été rapide. J’ai reçu le document sans retourner au guichet.",
  "Je n’arrive pas à sélectionner mon établissement et la page affiche une erreur.",
  "Je voudrais connaître le délai habituel et les pièces nécessaires pour cette démarche.",
  "Le paiement s’est bien passé, mais le site ne me permet pas de télécharger le reçu.",
  "Le formulaire était clair et le dossier était prêt à la date annoncée.",
  "Le code de vérification n’arrive toujours pas. Je ne peux pas terminer ma demande.",
];
const sent = new Counter("steady_sent");
const ok = new Counter("steady_ok");
const transport = new Counter("steady_transport");
const httpErrors = new Counter("steady_http_errors");
const duration = new Trend("steady_success_duration", true);
const stop = new Trend("traffic_stop_epoch_ms");
const beginning = new Trend("traffic_start_epoch_ms");
const slices = Array.from({ length: Math.ceil(seconds / 30) }, (_, i) => ({
  sent: new Counter("slice_sent_" + i),
  ok: new Counter("slice_ok_" + i),
  duration: new Trend("slice_success_duration_" + i, true),
}));
export const options = {
  discardResponseBodies: true,
  summaryTrendStats: ["p(95)", "min", "count"],
  thresholds: { "dropped_iterations{scenario:steady}": ["count>=0"] },
  scenarios: {
    warm: { executor: "constant-arrival-rate", rate: 80, timeUnit: "1s",
      duration: "15s", preAllocatedVUs: 24, maxVUs: 72, gracefulStop: "4s" },
    control: { executor: "constant-vus", exec: "control", vus: 1, duration: seconds + "s",
      startTime: "19s", gracefulStop: "0s" },
    steady: { executor: "constant-arrival-rate", rate: 400, timeUnit: "1s",
      duration: seconds + "s", startTime: "19s", preAllocatedVUs: 120, maxVUs: 600,
      gracefulStop: "4s" },
  },
};
export function control() {
  const elapsed = (Date.now() - exec.scenario.startTime) / 1000;
  if (elapsed >= minimumSeconds && http.get(__ENV.SIGNAL_URL.replace("/begin", "/done"), { timeout: "1s" }).status === 204) {
    stop.add(Date.now());
    exec.test.abort("Full batch completed and validated");
  }
  sleep(1);
}
export default function () {
  const steady = exec.scenario.name === "steady";
  const position = exec.scenario.iterationInTest;
  const start = exec.scenario.startTime;
  if (steady && position === 0) {
    beginning.add(start);
    http.get(__ENV.SIGNAL_URL, { timeout: "1s" });
  }
  const block = slices[Math.max(0, Math.min(slices.length - 1, Math.floor((Date.now() - start) / 30000)))];
  if (steady) {
    sent.add(1);
    block.sent.add(1);
  }
  const response = http.post(__ENV.API_URL + "/predict",
    JSON.stringify({ id_avis: "BENCH-" + exec.scenario.name + "-" + position, text: cases[position % cases.length] }),
    { headers: { "Content-Type": "application/json" }, timeout: "3s" });
  if (!steady) return;
  const success = response.status === 200;
  ok.add(Number(success));
  block.ok.add(Number(success));
  transport.add(Number(response.status === 0));
  httpErrors.add(Number(response.status > 0 && !success));
  if (success) {
    duration.add(response.timings.duration);
    block.duration.add(response.timings.duration);
  }
}
export function handleSummary(data) {
  const stats = (name) => data.metrics[name]?.values || {};
  const phaseStart = stats("traffic_start_epoch_ms").min;
  const stopEpoch = stats("traffic_stop_epoch_ms").min;
  const actual = stopEpoch ? Math.min(seconds, (stopEpoch - phaseStart) / 1000) : seconds;
  const summary = {
    seconds: actual,
    planned_seconds: seconds,
    stopped_after_batch: Boolean(stopEpoch),
    target_rps: 400,
    offered: Math.round(actual * 400),
    sent: stats("steady_sent").count || 0,
    ok: stats("steady_ok").count || 0,
    transport: stats("steady_transport").count || 0,
    http_errors: stats("steady_http_errors").count || 0,
    dropped: stats("dropped_iterations{scenario:steady}").count || 0,
    p95_success_ms: stats("steady_success_duration")["p(95)"] ?? null,
    phase_start_epoch: stats("traffic_start_epoch_ms").min / 1000,
    slices: slices.slice(0, Math.ceil(actual / 30)).map((_, i) => ({
      begin_second: 30 * i, end_second: Math.min(actual, 30 * (i + 1)),
      sent: stats("slice_sent_" + i).count || 0,
      ok: stats("slice_ok_" + i).count || 0,
      p95_success_ms: stats("slice_success_duration_" + i)["p(95)"] ?? null,
    })),
  };
  return { [__ENV.SUMMARY_PATH]: JSON.stringify(summary, null, 2) + "\n" };
}
