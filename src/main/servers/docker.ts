import { buildAll, downAll, upAll } from 'docker-compose'
import { setTimeout as sleep } from 'node:timers/promises'
import { execPromise } from '../helpers'

// A single startup probe is shared by the main server and every plugin.
export async function waitForDocker(signal: AbortSignal, onWaiting: () => void): Promise<boolean> {
	let delay = 5000
	while (!signal.aborted) {
		try {
			await execPromise('docker info', { signal, timeout: 5000 })
			return !signal.aborted
		} catch {
			if (signal.aborted) return false
			if (delay === 5000) onWaiting()
			try {
				await sleep(delay, undefined, { signal })
			} catch (error) {
				if (signal.aborted) return false
				throw error
			}
			delay = Math.min(delay * 2, 30000)
		}
	}
	return false
}

export async function startDockerCompose({
	cwd,
	config,
	onError,
	log = false,
	build = false
}: {
	cwd: string
	config: string
	onError: (err) => void
	log?: boolean
	build?: boolean
}): Promise<void> {
	await upAll({
		cwd,
		log,
		config,
		commandOptions: build ? ['--build'] : []
	}).then(() => {}, onError)
}

export async function stopDockerCompose({
	cwd,
	config,
	log = false
}: {
	cwd: string
	config: string
	log?: boolean
}): Promise<void> {
	await downAll({
		cwd,
		log,
		config
	})
}

export async function buildDockerCompose({
	cwd,
	config,
	onError
}: {
	cwd: string
	config: string
	onError: (err) => void
}): Promise<void> {
	await buildAll({
		cwd,
		log: false,
		config
	}).then(() => {}, onError)
}
