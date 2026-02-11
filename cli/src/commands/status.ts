import { Command } from "commander"
import chalk from "chalk"

type ServiceStatus = {
  name: string
  url: string
  status: "ok" | "error"
  detail?: string
}

export const statusCommand = new Command("status")
  .description("Check health of all platform services")
  .action(async (_opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const services = [
      { name: "Gateway", path: "/health" },
      { name: "Registry", path: "/v1/registry/health" },
      { name: "RAG", path: "/v1/rag/health" },
      { name: "Fine-Tuning", path: "/v1/finetune/health" },
      { name: "Agent", path: "/v1/agent/health" },
    ]

    console.log(chalk.bold("\nPlatform Health Check\n"))

    const results: ServiceStatus[] = []

    for (const svc of services) {
      try {
        const res = await fetch(`${gateway}${svc.path}`, {
          headers: { "X-API-Key": apiKey },
        })
        const body = await res.json()
        results.push({
          name: svc.name,
          url: `${gateway}${svc.path}`,
          status: res.ok ? "ok" : "error",
          detail: body.model ?? body.status ?? "",
        })
      } catch (e: any) {
        results.push({
          name: svc.name,
          url: `${gateway}${svc.path}`,
          status: "error",
          detail: e.message,
        })
      }
    }

    for (const r of results) {
      const icon = r.status === "ok" ? chalk.green("UP") : chalk.red("DOWN")
      const detail = r.detail ? chalk.gray(` (${r.detail})`) : ""
      console.log(`  ${icon}  ${r.name}${detail}`)
    }

    const up = results.filter((r) => r.status === "ok").length
    console.log(`\n  ${up}/${results.length} services healthy\n`)
  })
