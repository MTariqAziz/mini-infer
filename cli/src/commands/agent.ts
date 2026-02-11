import { Command } from "commander"
import chalk from "chalk"

const api = (gateway: string, path: string, apiKey: string, init?: RequestInit) =>
  fetch(`${gateway}/v1/agent${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": apiKey,
      ...init?.headers,
    },
  })

export const agentCommand = new Command("agent")
  .description("Agent runtime operations")

agentCommand
  .command("react")
  .description("Run a ReAct agent query")
  .argument("<query>", "Query for the agent")
  .option("-m, --model <model>", "Model to use")
  .action(async (query, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const body: Record<string, any> = { query }
    if (opts.model) body.model = opts.model

    console.log(chalk.bold("\nRunning ReAct agent...\n"))

    const res = await api(gateway, "/react", apiKey, {
      method: "POST",
      body: JSON.stringify(body),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    console.log(chalk.bold("Answer:"))
    console.log(`  ${data.answer}\n`)
    console.log(chalk.gray(`Iterations: ${data.iterations}`))

    if (data.thought_trace?.length) {
      console.log(chalk.bold("\nThought Trace:"))
      for (const thought of data.thought_trace) {
        console.log(chalk.gray(`  ${thought}`))
      }
    }
    console.log()
  })

agentCommand
  .command("multi")
  .description("Run a multi-agent workflow")
  .argument("<task>", "Task description for the agents")
  .option("-m, --model <model>", "Model to use")
  .option("--dynamic", "Enable dynamic agent spawning")
  .action(async (task, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const body: Record<string, any> = {
      task,
      dynamic_spawning: opts.dynamic ?? false,
    }
    if (opts.model) body.model = opts.model

    console.log(chalk.bold("\nRunning multi-agent workflow...\n"))

    const res = await api(gateway, "/multi-agent", apiKey, {
      method: "POST",
      body: JSON.stringify(body),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    console.log(chalk.bold("Output:"))
    console.log(`  ${data.output}\n`)
    console.log(chalk.gray(`Tasks: ${data.tasks_completed}/${data.tasks_total}`))

    if (data.memory_keys?.length) {
      console.log(chalk.bold("\nShared Memory Keys:"))
      for (const key of data.memory_keys) {
        console.log(chalk.gray(`  - ${key}`))
      }
    }

    if (data.trace?.length) {
      console.log(chalk.bold("\nExecution Trace:"))
      for (const entry of data.trace) {
        const status = entry.success ? chalk.green("OK") : chalk.red("FAIL")
        console.log(`  ${status}  ${entry.agent ?? "unknown"} — ${entry.task ?? ""}`)
      }
    }
    console.log()
  })

agentCommand
  .command("tools")
  .description("List available agent tools")
  .action(async (_opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const res = await api(gateway, "/tools", apiKey)
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    console.log(chalk.bold("\nAvailable Tools:\n"))
    for (const tool of data) {
      console.log(`  ${chalk.cyan(tool.name)}`)
      console.log(`    ${tool.description}`)
      if (tool.parameters?.length) {
        for (const p of tool.parameters) {
          const req = p.required ? chalk.red("*") : ""
          console.log(chalk.gray(`      ${p.name}${req}: ${p.description}`))
        }
      }
    }
    console.log()
  })
