import { mkdtemp, opendir, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { copyFirstFrameCommand } from './volume-copy.mjs'
import { copyFirstTiffPage } from './first-tiff-page.mjs'

export async function copyFirstFrameToVolume(
	{ volumeName, pluginFolderName },
	{ sourcePath, targetPath },
	run
) {
	const inputName = path.basename(sourcePath)
	if (!path.isAbsolute(sourcePath) || !inputName || inputName === '.' || inputName === '..') {
		throw new Error('Select a named, absolute input path')
	}
	if (
		typeof volumeName !== 'string' ||
		!/^[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(volumeName) ||
		typeof pluginFolderName !== 'string' ||
		!pluginFolderName ||
		/[/\\]/.test(pluginFolderName) ||
		['.', '..'].includes(pluginFolderName) ||
		typeof targetPath !== 'string' ||
		path.win32.isAbsolute(targetPath) ||
		targetPath.includes('\\') ||
		targetPath.split('/').includes('..')
	) {
		throw new Error('Expected a named volume and a target inside the plugin folder')
	}
	const target = path.posix.join(pluginFolderName, targetPath)
	const source = await stat(sourcePath)
	if (source.isDirectory()) {
		// Linux frame staging compares filenames bytewise. Keep just the minimum.
		let firstName
		for await (const entry of await opendir(sourcePath)) {
			if (
				!entry.isFile() ||
				!['.tif', '.tiff'].includes(path.extname(entry.name).toLowerCase())
			)
				continue
			const name = Buffer.from(entry.name)
			if (!firstName || name.compare(firstName) < 0) firstName = name
		}
		if (!firstName) throw new Error('Input directory does not contain any TIFF files')
		return run(
			copyFirstFrameCommand(
				sourcePath,
				firstName.toString(),
				volumeName,
				target,
				inputName,
				true
			)
		)
	}
	if (!source.isFile()) throw new Error('Expected a TIFF file or directory')
	const scratch = await mkdtemp(path.join(tmpdir(), 'ouroboros-first-frame-'))
	try {
		await copyFirstTiffPage(sourcePath, path.join(scratch, inputName))
		await run(copyFirstFrameCommand(scratch, inputName, volumeName, target, inputName, false))
	} finally {
		await rm(scratch, { recursive: true, force: true })
	}
}
