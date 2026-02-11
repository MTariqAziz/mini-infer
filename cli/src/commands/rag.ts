import { Command } from "commander"
import chalk from "chalk"
import { readFileSync, readdirSync, statSync } from "fs"
import { join, basename } from "path"

const api = (gateway: string, path: string, apiKey: string, init?: RequestInit) =>
  fetch(`${gateway}/v1/rag${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": apiKey,
      ...init?.headers,
    },
  })

export const ragCommand = new Command("rag")
  .description("RAG service operations")

ragCommand
  .command("ingest")
  .description("Ingest documents into the RAG system")
  .argument("<path>", "File or directory to ingest")
  .option("-c, --collection <name>", "Collection name", "default")
  .action(async (dirPath, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const files: string[] = []
    const stat = statSync(dirPath)
    if (stat.isDirectory()) {
      for (const f of readdirSync(dirPath)) {
        const fp = join(dirPath, f)
        if (statSync(fp).isFile()) files.push(fp)
      }
    } else {
      files.push(dirPath)
    }

    console.log(chalk.bold(`\nIngesting ${files.length} file(s)...\n`))

    for (const fp of files) {
      const content = readFileSync(fp, "utf-8")
      const res = await api(gateway, "/ingest", apiKey, {
        method: "POST",
        body: JSON.stringify({
          content,
          metadata: { source: basename(fp), collection: opts.collection },
        }),
      })
      if (res.ok) {
        console.log(chalk.green(`  Ingested: ${basename(fp)}`))
      } else {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        console.error(chalk.red(`  Failed: ${basename(fp)} — ${err.detail}`))
      }
    }
    console.log()
  })

ragCommand
  .command("query")
  .description("Query the RAG system")
  .argument("<question>", "Question to ask")
  .option("-m, --mode <mode>", "Retrieval mode (simple|hyde|multi_query)", "simple")
  .option("-k, --top-k <n>", "Number of results", "3")
  .option("-c, --collection <name>", "Collection name", "default")
  .action(async (question, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const res = await api(gateway, "/query", apiKey, {
      method: "POST",
      body: JSON.stringify({
        question,
        mode: opts.mode,
        top_k: parseInt(opts.topK),
        collection: opts.collection,
      }),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    console.log(chalk.bold("\nAnswer:\n"))
    console.log(data.answer ?? data.response ?? "")
    if (data.sources?.length) {
      console.log(chalk.bold("\nSources:"))
      for (const s of data.sources) {
        console.log(chalk.gray(`  - ${s.source ?? s.metadata?.source ?? "unknown"} (score: ${s.score?.toFixed(3) ?? "N/A"})`))
      }
    }
    console.log()
  })

ragCommand
  .command("evaluate")
  .description("Run RAG evaluation")
  .option("-c, --collection <name>", "Collection name", "default")
  .action(async (opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    console.log(chalk.bold("\nRunning RAG evaluation...\n"))

    const res = await api(gateway, "/evaluate", apiKey, {
      method: "POST",
      body: JSON.stringify({ collection: opts.collection }),
    })
    const data = await res.json()
    if (!res.ok) {
      console.error(chalk.red(data.detail))
      process.exit(1)
    }

    console.log(chalk.bold("Results:"))
    console.log(JSON.stringify(data, null, 2))
    console.log()
  })

ragCommand
  .command("feedback")
  .description("Submit feedback for a query")
  .argument("<query-id>", "Query ID to provide feedback for")
  .argument("<sentiment>", "Feedback sentiment (positive|negative)")
  .option("--comment <text>", "Optional comment")
  .action(async (queryId, sentiment, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const res = await api(gateway, "/feedback", apiKey, {
      method: "POST",
      body: JSON.stringify({
        query_id: queryId,
        sentiment,
        comment: opts.comment ?? "",
      }),
    })
    if (res.ok) {
      console.log(chalk.green("Feedback submitted."))
    } else {
      const err = await res.json().catch(() => ({ detail: res.statusText }))
      console.error(chalk.red(err.detail))
      process.exit(1)
    }
  })
