import { Command } from "commander"
import chalk from "chalk"

export const completionsCommand = new Command("completions")
  .description("Run inference completion")
  .argument("<prompt>", "The prompt to complete")
  .option("-m, --model <model>", "Model to use")
  .option("-t, --temperature <temp>", "Temperature", "0.7")
  .option("--max-tokens <n>", "Max tokens to generate", "256")
  .option("--stream", "Stream the response")
  .action(async (prompt, opts, cmd) => {
    const { gateway, apiKey } = cmd.optsWithGlobals()

    const body: Record<string, any> = {
      prompt,
      temperature: parseFloat(opts.temperature),
      max_tokens: parseInt(opts.maxTokens),
    }
    if (opts.model) body.model = opts.model
    if (opts.stream) body.stream = true

    try {
      const res = await fetch(`${gateway}/v1/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-API-Key": apiKey,
        },
        body: JSON.stringify(body),
      })

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        console.error(chalk.red(`Error ${res.status}: ${err.detail}`))
        process.exit(1)
      }

      if (opts.stream && res.body) {
        const reader = res.body.getReader()
        const decoder = new TextDecoder()
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          const chunk = decoder.decode(value, { stream: true })
          for (const line of chunk.split("\n")) {
            if (line.startsWith("data: ")) {
              const data = line.slice(6).trim()
              if (data === "[DONE]") break
              try {
                const parsed = JSON.parse(data)
                process.stdout.write(parsed.text ?? parsed.response ?? "")
              } catch {
                process.stdout.write(data)
              }
            }
          }
        }
        console.log()
      } else {
        const data = await res.json()
        console.log(chalk.bold("\nCompletion:\n"))
        console.log(data.text ?? data.response ?? JSON.stringify(data, null, 2))
        if (data.usage) {
          console.log(chalk.gray(`\nTokens: ${data.usage.total_tokens ?? "N/A"}`))
        }
      }
    } catch (e: any) {
      console.error(chalk.red(`Request failed: ${e.message}`))
      process.exit(1)
    }
  })
