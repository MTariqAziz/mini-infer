import { Command } from "commander"
import chalk from "chalk"
import { readFileSync } from "fs"

const api = (gateway: string, path: string, apiKey: string, init?: RequestInit) =>
  fetch(`${gateway}/v1/registry${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": apiKey,
      ...init?.headers,
    },
  })

export const registryCommand = new Command("registry")
  .description("Model registry operations")

registryCommand
  .command("list")
  .description("List all registered models")
  .action(async (_opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()
    const res = await api(gateway, "/models", apiKey)
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }
    if (data.length === 0) {
      console.log(chalk.yellow("No models registered."))
      return
    }
    console.log(chalk.bold("\nRegistered Models:\n"))
    for (const m of data) {
      console.log(`  ${chalk.cyan(m.name)}  ${chalk.gray(m.description ?? "")}`)
      console.log(`    ID: ${m.id}  Created: ${m.created_at}`)
    }
    console.log()
  })

registryCommand
  .command("create")
  .description("Register a new model")
  .argument("<name>", "Model name")
  .option("-d, --description <desc>", "Model description", "")
  .option("--owner <owner>", "Model owner", "cli-user")
  .option("--tags <tags>", "Comma-separated tags", "")
  .action(async (name, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()
    const body = {
      name,
      description: opts.description,
      owner: opts.owner,
      tags: opts.tags ? opts.tags.split(",").map((t: string) => t.trim()) : [],
    }
    const res = await api(gateway, "/models", apiKey, {
      method: "POST",
      body: JSON.stringify(body),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }
    console.log(chalk.green(`Model '${name}' created with ID: ${data.id}`))
  })

registryCommand
  .command("upload")
  .description("Upload a model version")
  .argument("<model-name>", "Model name")
  .argument("<file-path>", "Path to model artifact")
  .option("-v, --version <ver>", "Semantic version", "1.0.0")
  .option("--framework <fw>", "Framework", "pytorch")
  .option("--description <desc>", "Version description", "")
  .action(async (modelName, filePath, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    // First create version metadata
    const versionBody = {
      version: opts.version,
      framework: opts.framework,
      description: opts.description,
    }
    const res = await api(gateway, `/models/${modelName}/versions`, apiKey, {
      method: "POST",
      body: JSON.stringify(versionBody),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    // Upload artifact
    const fileData = readFileSync(filePath)
    const uploadRes = await fetch(
      `${gateway}/v1/registry/models/${modelName}/versions/${opts.version}/upload`,
      {
        method: "POST",
        headers: { "X-API-Key": apiKey },
        body: fileData,
      },
    )
    if (!uploadRes.ok) {
      const err = await uploadRes.json().catch(() => ({ detail: uploadRes.statusText }))
      console.error(chalk.red(err.detail))
      process.exit(1)
    }
    console.log(chalk.green(`Version ${opts.version} uploaded for '${modelName}'`))
  })

registryCommand
  .command("promote")
  .description("Promote a model version to a new stage")
  .argument("<model-name>", "Model name")
  .argument("<version>", "Version to promote")
  .argument("<stage>", "Target stage (staging|production)")
  .action(async (modelName, version, stage, _opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()
    const res = await api(gateway, `/models/${modelName}/versions/${version}/promote`, apiKey, {
      method: "POST",
      body: JSON.stringify({ stage }),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }
    console.log(chalk.green(`'${modelName}' v${version} promoted to ${stage}`))
  })

registryCommand
  .command("compare")
  .description("Compare two model versions")
  .argument("<model-name>", "Model name")
  .argument("<version-a>", "First version")
  .argument("<version-b>", "Second version")
  .action(async (modelName, versionA, versionB, _opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()
    const res = await api(
      gateway,
      `/models/${modelName}/compare?version_a=${versionA}&version_b=${versionB}`,
      apiKey,
    )
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }
    console.log(chalk.bold("\nVersion Comparison:\n"))
    console.log(JSON.stringify(data, null, 2))
  })
