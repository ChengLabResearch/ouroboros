import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import test from 'node:test'

const validator = fileURLToPath(new URL('../validate-npm-audit.mjs', import.meta.url))
const sprintfAdvisory = 'GHSA-hp3w-g68c-fv3c'
const globAdvisory = 'GHSA-c6wh-w8c3-cv3g'

function advisory(name, id) {
	return { name, url: `https://github.com/advisories/${id}` }
}

// npm propagates this single source advisory through a cyclic packaging graph.
function packagingReport() {
	return {
		vulnerabilities: {
			'electron-builder': { via: ['app-builder-lib', 'dmg-builder'] },
			'app-builder-lib': {
				via: ['dmg-builder', 'electron-builder-squirrel-windows', '@electron/get']
			},
			'dmg-builder': { via: ['app-builder-lib'] },
			'electron-builder-squirrel-windows': { via: ['app-builder-lib'] },
			'@electron/get': { via: ['global-agent'] },
			'global-agent': { via: ['roarr'] },
			roarr: { via: ['sprintf-js'] },
			'sprintf-js': { via: [advisory('sprintf-js', sprintfAdvisory)] }
		}
	}
}

function runAudit(report, { status = 1, packages = {} } = {}) {
	const directory = mkdtempSync(join(tmpdir(), 'ouroboros-audit-test-'))
	try {
		writeFileSync(join(directory, 'package-lock.json'), JSON.stringify({ packages }))
		const npm = join(directory, 'npm.cjs')
		writeFileSync(
			npm,
			`console.log(${JSON.stringify(typeof report === 'string' ? report : JSON.stringify(report))}); process.exit(${status});`
		)
		const result = spawnSync(process.execPath, [validator], {
			cwd: directory,
			env: { ...process.env, npm_execpath: npm },
			encoding: 'utf8'
		})
		assert.ifError(result.error)
		return result
	} finally {
		rmSync(directory, { recursive: true, force: true })
	}
}

test('limits the minimatch exception to nodes locked as development dependencies', () => {
	const node = 'node_modules/minimatch'
	const report = {
		vulnerabilities: {
			minimatch: { via: [advisory('minimatch', 'GHSA-g3hv-75wg-m249')], nodes: [node] }
		}
	}
	const result = runAudit(report, { packages: { [node]: { dev: true } } })
	assert.equal(result.status, 0, result.stderr)
	assert.match(result.stderr, /development-only/)
	assert.equal(runAudit(report, { packages: { [node]: { dev: false } } }).status, 1)
	assert.equal(runAudit(report).status, 1)
	delete report.vulnerabilities.minimatch.nodes
	assert.equal(runAudit(report, { packages: { [node]: { dev: true } } }).status, 1)
})

test('accepts the reviewed sprintf advisory and its cyclic packaging dependents', () => {
	const result = runAudit(packagingReport())
	assert.equal(result.status, 0, result.stderr)
	assert.match(result.stderr, new RegExp(sprintfAdvisory))
	assert.match(result.stderr, /fixed logging format strings/)
})

test('rejects another advisory even on an approved source or downstream package', () => {
	for (const name of ['sprintf-js', 'app-builder-lib']) {
		const report = packagingReport()
		report.vulnerabilities[name].via.push(advisory(name, 'GHSA-test-test-test'))
		assert.equal(runAudit(report).status, 1)
	}
})

test('rejects an unreviewed dependent and a new edge between reviewed packages', () => {
	const extraDependent = packagingReport()
	extraDependent.vulnerabilities['other-tool'] = { via: ['sprintf-js'] }
	assert.equal(runAudit(extraDependent).status, 1)
	const newEdge = packagingReport()
	newEdge.vulnerabilities['electron-builder'].via.push('sprintf-js')
	assert.equal(runAudit(newEdge).status, 1)
})

test('rejects cycles without an advisory and missing dependency findings', () => {
	assert.equal(
		runAudit({
			vulnerabilities: {
				'app-builder-lib': { via: ['dmg-builder'] },
				'dmg-builder': { via: ['app-builder-lib'] }
			}
		}).status,
		1
	)
	const report = packagingReport()
	delete report.vulnerabilities['sprintf-js']
	assert.equal(runAudit(report).status, 1)
})

test('matches advisory URLs exactly and only at the approved source package', () => {
	const report = packagingReport()
	report.vulnerabilities['sprintf-js'].via[0].url += '-different-advisory'
	assert.equal(runAudit(report).status, 1)
	const wrongSource = packagingReport()
	wrongSource.vulnerabilities.roarr.via = [advisory('roarr', sprintfAdvisory)]
	assert.equal(runAudit(wrongSource).status, 1)
})

test('limits the glob advisory to reviewed dev-only paths and checks every locked copy', () => {
	const glob = 'node_modules/glob'
	const asar = 'node_modules/@electron/asar'
	const report = {
		vulnerabilities: {
			'@electron/asar': { via: ['glob'], nodes: [asar] },
			glob: { via: [advisory('glob', globAdvisory)], nodes: [glob] }
		}
	}
	const packages = { [asar]: { dev: true }, [glob]: { dev: true, version: '7.2.3' } }
	const accepted = runAudit(report, { packages })
	assert.equal(accepted.status, 0, accepted.stderr)
	assert.match(accepted.stderr, new RegExp(globAdvisory))

	assert.equal(runAudit(report, { packages: { ...packages, [asar]: { dev: false } } }).status, 1)
	const nested = asar + '/node_modules/glob'
	report.vulnerabilities.glob.nodes.push(nested)
	for (const copy of [
		{ dev: true, version: '14.0.5' },
		{ dev: false, version: '7.2.3' }
	]) {
		assert.equal(runAudit(report, { packages: { ...packages, [nested]: copy } }).status, 1)
	}
})

test('allows a clean audit and rejects unavailable, malformed, or unexplained failed audits', () => {
	assert.equal(runAudit({ vulnerabilities: {} }, { status: 0 }).status, 0)
	assert.equal(runAudit({ error: { code: 'E503' } }).status, 1)
	assert.equal(runAudit('invalid JSON').status, 1)
	assert.equal(runAudit({ vulnerabilities: {} }).status, 1)
	assert.equal(runAudit(packagingReport(), { status: 2 }).status, 1)
})
