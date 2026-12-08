import { spawnSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { npmInvocation } from './lib/npm.mjs'

const exceptions = [
	{
		advisory: 'GHSA-g3hv-75wg-m249',
		sourcePackage: 'minimatch',
		developmentOnly: true,
		// Reviewed 2026-11-01: these lint/build consumers use trusted configuration
		// patterns and do not enable the advisory's optimizationLevel >= 2 path.
		// Keep the exception within the reviewed development dependency graph.
		via: {
			'@electron-toolkit/eslint-config-prettier': [
				'eslint',
				'eslint-config-prettier',
				'eslint-plugin-prettier'
			],
			'@electron-toolkit/eslint-config-ts': ['eslint', 'typescript-eslint'],
			'@electron/asar': ['glob', 'minimatch'],
			'@electron/universal': ['@electron/asar', 'dir-compare', 'minimatch'],
			'@eslint-community/eslint-utils': ['eslint'],
			'@eslint/config-array': ['minimatch'],
			'@eslint/eslintrc': ['minimatch'],
			'@typescript-eslint/eslint-plugin': [
				'@typescript-eslint/parser',
				'@typescript-eslint/type-utils',
				'@typescript-eslint/utils',
				'eslint'
			],
			'@typescript-eslint/parser': ['@typescript-eslint/typescript-estree', 'eslint'],
			'@typescript-eslint/type-utils': [
				'@typescript-eslint/typescript-estree',
				'@typescript-eslint/utils',
				'eslint'
			],
			'@typescript-eslint/typescript-estree': ['minimatch'],
			'@typescript-eslint/utils': [
				'@eslint-community/eslint-utils',
				'@typescript-eslint/typescript-estree',
				'eslint'
			],
			'app-builder-lib': [
				'@electron/asar',
				'@electron/universal',
				'dmg-builder',
				'ejs',
				'electron-builder-squirrel-windows',
				'minimatch'
			],
			'dir-compare': ['minimatch'],
			'dmg-builder': ['app-builder-lib'],
			ejs: ['jake'],
			'electron-builder': ['app-builder-lib', 'dmg-builder'],
			'electron-builder-squirrel-windows': ['app-builder-lib', 'electron-winstaller'],
			'electron-winstaller': ['@electron/asar', 'temp'],
			eslint: [
				'@eslint-community/eslint-utils',
				'@eslint/config-array',
				'@eslint/eslintrc',
				'minimatch'
			],
			'eslint-config-prettier': ['eslint'],
			'eslint-plugin-prettier': ['eslint', 'eslint-config-prettier'],
			'eslint-plugin-react': ['minimatch'],
			filelist: ['minimatch'],
			glob: ['minimatch'],
			jake: ['filelist'],
			minimatch: [],
			rimraf: ['glob'],
			temp: ['rimraf'],
			'typescript-eslint': [
				'@typescript-eslint/eslint-plugin',
				'@typescript-eslint/parser',
				'@typescript-eslint/typescript-estree',
				'@typescript-eslint/utils',
				'eslint'
			]
		},
		reason: 'Reviewed development-only lint/build patterns do not enable optimizationLevel >= 2.'
	},
	{
		advisory: 'GHSA-c6wh-w8c3-cv3g',
		sourcePackage: 'glob',
		sourceVersion: '7.2.3',
		developmentOnly: true,
		// @electron/asar and rimraf use glob's v7 callback API. In 7.2.3,
		// common.js ignoreMap compiles each supplied pattern directly.
		via: {
			'@electron/asar': ['glob'],
			'@electron/universal': ['@electron/asar'],
			'app-builder-lib': [
				'@electron/asar',
				'@electron/universal',
				'dmg-builder',
				'electron-builder-squirrel-windows'
			],
			'dmg-builder': ['app-builder-lib'],
			'electron-builder': ['app-builder-lib', 'dmg-builder'],
			'electron-builder-squirrel-windows': ['app-builder-lib', 'electron-winstaller'],
			'electron-winstaller': ['@electron/asar', 'temp'],
			glob: [],
			rimraf: ['glob'],
			temp: ['rimraf']
		},
		reason: 'The reviewed glob 7.2.3 packaging dependency does not interpolate root or cwd into ignore patterns.'
	},
	{
		advisory: 'GHSA-hp3w-g68c-fv3c',
		sourcePackage: 'sprintf-js',
		// Reviewed 2026-10-06: global-agent's roarr logging uses fixed format
		// strings. Application input cannot supply sprintf precision specifiers.
		// Limit this exception to the reviewed Electron packaging chain, including
		// npm's cyclic propagated findings. Reassess if the input boundary changes.
		via: {
			'sprintf-js': [],
			roarr: ['sprintf-js'],
			'global-agent': ['roarr'],
			'@electron/get': ['global-agent'],
			'app-builder-lib': [
				'@electron/get',
				'dmg-builder',
				'electron-builder-squirrel-windows'
			],
			'dmg-builder': ['app-builder-lib'],
			'electron-builder-squirrel-windows': ['app-builder-lib'],
			'electron-builder': ['app-builder-lib', 'dmg-builder']
		},
		reason: 'Electron packaging uses fixed logging format strings; application input cannot supply them.'
	}
]

const npm = npmInvocation(['audit', '--json'])
const audit = spawnSync(npm.command, npm.args, {
	encoding: 'utf8',
	stdio: ['ignore', 'pipe', 'inherit']
})

if (audit.error) {
	throw audit.error
}

let report
try {
	report = JSON.parse(audit.stdout)
} catch {
	console.error('npm audit did not return valid JSON.')
	process.exit(1)
}

if (audit.status === 0) {
	console.log('npm audit found no vulnerabilities.')
	process.exit(0)
}

if (audit.status !== 1 || report.error || !report.vulnerabilities) {
	console.error(report.message || 'npm audit failed before producing a vulnerability report.')
	process.exit(1)
}

const vulnerabilities = report.vulnerabilities
const reportedPackages = Object.keys(vulnerabilities)
if (reportedPackages.length === 0) {
	console.error('npm audit failed without reporting a vulnerability.')
	process.exit(1)
}

const appliedExceptions = new Set()
let lockedPackages
const unapprovedPackages = reportedPackages.filter((packageName) => {
	const exception = exceptions.find((candidate) => validateFinding(packageName, candidate))
	if (!exception) return true
	appliedExceptions.add(exception)
	return false
})

if (unapprovedPackages.length > 0) {
	console.error(`npm audit reported unapproved findings for: ${unapprovedPackages.join(', ')}`)
	process.exit(1)
}

for (const exception of appliedExceptions) {
	console.warn(`Accepted reviewed npm audit finding ${exception.advisory}: ${exception.reason}`)
}

function validateFinding(packageName, exception) {
	const seen = new Set()
	let foundAdvisory = false

	function visit(name) {
		if (!Object.hasOwn(exception.via, name) || !Object.hasOwn(vulnerabilities, name))
			return false
		if (seen.has(name)) return true
		seen.add(name)
		const finding = vulnerabilities[name]
		if (!finding || !Array.isArray(finding.via) || finding.via.length === 0) return false
		const sourceVersion = name === exception.sourcePackage && exception.sourceVersion
		if (exception.developmentOnly || sourceVersion) {
			if (!Array.isArray(finding.nodes) || finding.nodes.length === 0) return false
			lockedPackages ??= JSON.parse(
				readFileSync(join(process.cwd(), 'package-lock.json'), 'utf8')
			).packages
			for (const node of finding.nodes) {
				const locked = lockedPackages?.[node]
				if (exception.developmentOnly && locked?.dev !== true) return false
				if (sourceVersion && locked?.version !== sourceVersion) return false
			}
		}

		return finding.via.every((source) => {
			if (typeof source === 'string') {
				return exception.via[name].includes(source) && visit(source)
			}
			const approved =
				name === exception.sourcePackage &&
				source !== null &&
				typeof source === 'object' &&
				source.name === name &&
				source.url === `https://github.com/advisories/${exception.advisory}`
			if (approved) foundAdvisory = true
			return approved
		})
	}

	// Cycles in npm's propagated findings are allowed only when every edge is
	// reviewed and the traversal actually reaches the approved source advisory.
	return visit(packageName) && foundAdvisory
}
