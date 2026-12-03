import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, lstatSync, readdirSync, readFileSync } from "node:fs";
import { createConnection } from "node:net";
import path from "node:path";

const SKIP_DIRS = new Set(["__pycache__", ".toolchain_build", ".pytest_cache"]);

function rpc(payload: Record<string, unknown>): Promise<any> {
  const sockPath = process.env.PTOBENCH_PI_TOOL_SOCKET;
  if (!sockPath) return Promise.reject(new Error("PTOmni guard socket unavailable"));
  return new Promise((resolve, reject) => {
    const sock = createConnection({ path: sockPath });
    sock.setEncoding("utf8");
    sock.setTimeout(15_000, () => sock.destroy(new Error("PTOmni guard socket timed out")));
    let buf = "", done = false;
    sock.once("connect", () => sock.write(JSON.stringify(payload) + "\n"));
    sock.on("data", (chunk: string) => {
      buf += chunk;
      const nl = buf.indexOf("\n");
      if (nl < 0) return;
      done = true; sock.end();
      try { resolve(JSON.parse(buf.slice(0, nl))); } catch (err) { reject(err); }
    });
    sock.once("error", reject);
    sock.once("close", () => { if (!done) reject(new Error("PTOmni guard closed without reply")); });
  });
}

function hashTree(dir: string): string {
  if (!existsSync(dir)) return "";
  const h = createHash("sha256");
  const walk = (cur: string, pfx: string) => {
    for (const name of readdirSync(cur).sort()) {
      if (SKIP_DIRS.has(name)) continue;
      const full = path.join(cur, name);
      let st; try { st = lstatSync(full); } catch { continue; }
      if (st.isSymbolicLink()) continue;
      const rel = pfx ? `${pfx}/${name}` : name;
      if (st.isDirectory()) walk(full, rel);
      else if (st.isFile()) { h.update(rel + "\0"); h.update(readFileSync(full)); h.update("\0"); }
    }
  };
  walk(dir, "");
  return h.digest("hex");
}

function parseCmd(command: string, baseCwd: string): { kind: "evaluate" | "profile"; ws: string | null } | null {
  const m = command.match(/\bptobench\s+(evaluate|profile)\b([^\n;|&]*)/);
  if (!m) return null;
  let cwd = baseCwd;
  const cd = command.match(/\bcd\s+([^\s;&|]+)\s*(?:&&|;)/);
  if (cd) cwd = path.resolve(baseCwd, cd[1].replace(/^['"]|['"]$/g, ""));
  let wsArg = ".";
  const toks = (m[2] || "").trim().split(/\s+/).filter(Boolean);
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === "--help" || t === "-h") return null;
    if (/^(?:\d*[<>]+&?\d*|&>)/.test(t)) { if (/^(?:\d*[<>]+|&>)$/.test(t)) i++; continue; }
    if (t.startsWith("-")) { if (t === "--mode" || t === "-m") i++; continue; }
    wsArg = t.replace(/^['"]|['"]$/g, ""); break;
  }
  const target = path.resolve(cwd, wsArg);
  return { kind: m[1] as "evaluate" | "profile", ws: existsSync(path.join(target, "candidate")) ? target : null };
}

function runShell(cmd: string, cwd: string, timeout: number): { ok: boolean; timedOut: boolean; out: string } {
  const sh = process.env.PTOBENCH_GUARD_SHELL || path.join(process.env.PTOBENCH_PI_TOOLS_DIR || "/run/ptobench/internal/pi-tools", "ptobench-shell");
  if (!existsSync(sh)) return (process.env.PTOBENCH_SANDBOX === "1" || process.env.PTOBENCH_PI_TOOLS_DIR) ? { ok: false, timedOut: false, out: `ptobench-shell unavailable: ${sh}` } : { ok: true, timedOut: false, out: "" };
  try {
    return { ok: true, timedOut: false, out: String(execFileSync(sh, ["-c", cmd], { cwd, timeout, encoding: "utf8", maxBuffer: 4 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"] }) || "") };
  } catch (err: any) {
    const out = `${err?.stdout || ""}\n${err?.stderr || ""}`.trim();
    return { ok: false, timedOut: err?.code === "ETIMEDOUT", out: out.slice(-1600) || String(err?.message || err) };
  }
}

export default function (pi: any) {
  const cache = new Map<string, { cand: string; simpler: string; ptoIsa: string; pyptoCpp: string }>();

  pi.registerTool({
    name: "restore_champion", label: "Restore Champion",
    description: "Restore the fastest verified candidate/ snapshot into a workspace before pivoting or spending the final hardware action.",
    parameters: { type: "object", properties: { workspace: { type: "string", description: "Optional workspace name (defaults to worker_000)." } }, additionalProperties: false },
    async execute(toolCallId: string, params: Record<string, unknown>) {
      const reply = await rpc({ action: "restore_champion", tool_call_id: toolCallId, arguments: params || {} });
      cache.clear();
      return reply;
    },
  });

  pi.on("session_start", async () => {
    await rpc({ action: "registered", names: pi.getAllTools().map((t: any) => t.name), active_names: pi.getActiveTools() }).catch(() => {});
  });

  pi.on("tool_call", async (event: any, ctx: any) => {
    if (event.toolName !== "bash" || typeof event.input?.command !== "string") return undefined;
    const parsed = parseCmd(event.input.command, ctx?.cwd || process.cwd());
    if (!parsed?.ws) return undefined;
    const ws = parsed.ws, qWs = JSON.stringify(ws);
    const cand = hashTree(path.join(ws, "candidate"));
    const simpler = hashTree(path.join(ws, "candidate/toolchain/simpler"));
    const ptoIsa = hashTree(path.join(ws, "candidate/toolchain/pto_isa"));
    const pyptoCpp = hashTree(path.join(ws, "candidate/toolchain/pypto_cpp"));
    const prev = cache.get(ws);
    if (prev && prev.cand === cand) return undefined;
    if (simpler && (!prev || prev.simpler !== simpler || prev.ptoIsa !== ptoIsa)) {
      let platFlag = "";
      try { const p = JSON.parse(readFileSync(path.join(ws, ".benchmark_context/environment.json"), "utf8"))?.platform; if (typeof p === "string" && /^[A-Za-z0-9_.-]+$/.test(p)) platFlag = ` --platform ${p}`; } catch {}
      const r = runShell(`ptobench-toolchain build simpler ${qWs}${platFlag}`, ws, 180_000);
      if (!r.ok) return { block: true, reason: `[PTOmni 0-Budget Gate] Blocked before spending hardware action: ptobench-toolchain build simpler failed:\n${r.out}` };
    }
    if (pyptoCpp && (!prev || prev.pyptoCpp !== pyptoCpp)) {
      const r = runShell(`ptobench-toolchain build pypto-core ${qWs}`, ws, 180_000);
      if (!r.ok) return { block: true, reason: `[PTOmni 0-Budget Gate] Blocked before spending hardware action: ptobench-toolchain build pypto-core failed:\n${r.out}` };
    }
    let comp = runShell(`ptobench-toolchain compile ${qWs}`, ws, 90_000);
    if (!comp.ok && comp.timedOut) comp = runShell(`ptobench-toolchain compile ${qWs} --no-ccec`, ws, 60_000);
    if (!comp.ok) return { block: true, reason: `[PTOmni 0-Budget Gate] Blocked before spending hardware action: ptobench-toolchain compile failed:\n${comp.out}` };
    cache.set(ws, { cand, simpler, ptoIsa, pyptoCpp });
    return undefined;
  });

  pi.on("tool_result", async (event: any, ctx: any) => {
    if (event.toolName !== "bash" || typeof event.input?.command !== "string") return undefined;
    const parsed = parseCmd(event.input.command, ctx?.cwd || process.cwd());
    if (!parsed) return undefined;
    try {
      const reply = await rpc({ action: parsed.kind === "evaluate" ? "post_evaluate" : "post_profile", workspace: parsed.ws ? path.basename(parsed.ws) : "" });
      return reply?.text ? { content: [...(event.content || []), { type: "text", text: `\n${reply.text}` }] } : undefined;
    } catch { return undefined; }
  });
}
