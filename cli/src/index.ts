#!/usr/bin/env bun
/**
 * AI Inference Platform CLI
 * Talks to the API Gateway at http://localhost:8000
 */

import { Command } from "commander"
import chalk from "chalk"
import { statusCommand } from "./commands/status"
import { completionsCommand } from "./commands/completions"
import { registryCommand } from "./commands/registry"
import { ragCommand } from "./commands/rag"
import { finetuneCommand } from "./commands/finetune"
import { agentCommand } from "./commands/agent"

const program = new Command()

program
  .name("platform")
  .description("AI Inference Platform CLI")
  .version("1.0.0")
  .option("--gateway <url>", "Gateway URL", "http://localhost:8000")
  .option("--api-key <key>", "API key", "key-a-xxx")

program.addCommand(statusCommand)
program.addCommand(completionsCommand)
program.addCommand(registryCommand)
program.addCommand(ragCommand)
program.addCommand(finetuneCommand)
program.addCommand(agentCommand)

program.parse()
