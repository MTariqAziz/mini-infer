import { Command } from "commander"
import chalk from "chalk"

const api = (gateway: string, path: string, apiKey: string, init?: RequestInit) =>
  fetch(`${gateway}/v1/finetune${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": apiKey,
      ...init?.headers,
    },
  })

export const finetuneCommand = new Command("finetune")
  .description("Fine-tuning job management")

finetuneCommand
  .command("submit")
  .description("Submit a new fine-tuning job")
  .option("-m, --model <model>", "Base model", "smollm2:360m")
  .option("-d, --dataset <path>", "Dataset name or path", "sample_data.jsonl")
  .option("--epochs <n>", "Number of epochs", "1")
  .option("--lr <rate>", "Learning rate", "2e-4")
  .option("--batch-size <n>", "Batch size", "4")
  .option("--lora-r <n>", "LoRA rank", "8")
  .option("--lora-alpha <n>", "LoRA alpha", "16")
  .action(async (opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const body = {
      base_model: opts.model,
      dataset: opts.dataset,
      epochs: parseInt(opts.epochs),
      learning_rate: parseFloat(opts.lr),
      batch_size: parseInt(opts.batchSize),
      lora_r: parseInt(opts.loraR),
      lora_alpha: parseInt(opts.loraAlpha),
    }

    const res = await api(gateway, "/jobs", apiKey, {
      method: "POST",
      body: JSON.stringify(body),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }
    console.log(chalk.green(`Job submitted: ${data.job_id}`))
    console.log(chalk.gray(`Status: ${data.status}`))
  })

finetuneCommand
  .command("list")
  .description("List all fine-tuning jobs")
  .action(async (_opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const res = await api(gateway, "/jobs", apiKey)
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    if (data.length === 0) {
      console.log(chalk.yellow("No fine-tuning jobs."))
      return
    }

    console.log(chalk.bold("\nFine-Tuning Jobs:\n"))
    for (const job of data) {
      const color =
        job.status === "completed" ? chalk.green :
        job.status === "running" ? chalk.blue :
        job.status === "failed" ? chalk.red :
        chalk.yellow
      console.log(`  ${color(job.status.padEnd(10))}  ${job.job_id}  ${chalk.gray(job.base_model ?? "")}`)
    }
    console.log()
  })

finetuneCommand
  .command("status")
  .description("Get status of a fine-tuning job")
  .argument("<job-id>", "Job ID")
  .option("-l, --logs", "Show training logs")
  .action(async (jobId, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const res = await api(gateway, `/jobs/${jobId}`, apiKey)
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    console.log(chalk.bold("\nJob Details:\n"))
    console.log(`  ID:      ${data.job_id}`)
    console.log(`  Status:  ${data.status}`)
    console.log(`  Model:   ${data.base_model ?? "N/A"}`)
    if (data.started_at) console.log(`  Started: ${data.started_at}`)
    if (data.finished_at) console.log(`  Finished: ${data.finished_at}`)
    if (data.metrics) {
      console.log(chalk.bold("\n  Metrics:"))
      for (const [k, v] of Object.entries(data.metrics)) {
        console.log(`    ${k}: ${v}`)
      }
    }

    if (opts.logs) {
      const logsRes = await api(gateway, `/jobs/${jobId}/logs`, apiKey)
      const logsData = await logsRes.json()
      if (logsRes.ok && logsData.logs) {
        console.log(chalk.bold("\n  Logs:"))
        for (const line of logsData.logs) {
          console.log(chalk.gray(`    ${line}`))
        }
      }
    }
    console.log()
  })
