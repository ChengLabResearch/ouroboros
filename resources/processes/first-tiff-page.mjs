// Copy one raster without decoding it. TIFF offsets are file-relative: the first
// IFD, its tag values and its strips/tiles need not be adjacent or in file order.
import { open } from 'node:fs/promises'

// TIFF 6.0 / BigTIFF field widths. Only raster tags travel with a preview:
// private metadata and pointers to other IFDs do not describe its pixels.
const fieldWidths = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4, 0, 0, 8, 8, 8]
const rasterTags = new Set([
	254, 256, 257, 258, 259, 262, 263, 264, 265, 266, 273, 274, 277, 278, 279, 280, 281, 282, 283,
	284, 286, 287, 290, 291, 292, 293, 296, 301, 317, 318, 319, 320, 321, 322, 323, 324, 325, 32997,
	32998, 332, 333, 334, 336, 338, 339, 340, 341, 342, 34675, 347, 529, 530, 531, 532
])

export async function copyFirstTiffPage(source, destination) {
	const input = await open(source, 'r')
	try {
		const { size } = await input.stat()
		function checkRange(offset, length) {
			if (
				!Number.isSafeInteger(offset) ||
				!Number.isSafeInteger(length) ||
				offset < 0 ||
				length < 0 ||
				offset > size - length
			) {
				throw new Error('First TIFF page references data outside the input')
			}
		}
		async function read(offset, length) {
			checkRange(offset, length)
			const bytes = Buffer.alloc(length)
			let done = 0
			while (done < length) {
				const { bytesRead } = await input.read(bytes, done, length - done, offset + done)
				if (!bytesRead) throw new Error('Unexpected end of TIFF')
				done += bytesRead
			}
			return bytes
		}
		const { metadata, segments } = await firstPageLayout(read, checkRange)
		// The zero-filled next-IFD offset terminates this standalone page.
		const output = await open(destination, 'wx')
		try {
			await output.writeFile(metadata)
			for (const { offset, length } of segments) {
				for (let copied = 0; copied < length; ) {
					const chunk = await read(offset + copied, Math.min(256 * 1024, length - copied))
					await output.writeFile(chunk)
					copied += chunk.length
				}
			}
		} finally {
			await output.close()
		}
	} finally {
		await input.close()
	}
}

async function firstPageLayout(read, checkRange) {
	const header = await read(0, 8)
	const order = header.toString('ascii', 0, 2)
	if (order !== 'II' && order !== 'MM') throw new Error('Invalid TIFF byte order')
	const endian = order === 'II' ? 'LE' : 'BE'
	function uint(bytes, offset, width) {
		return width === 8
			? Number(bytes['readBigUInt64' + endian](offset))
			: bytes['readUInt' + endian](offset, width)
	}
	function put(bytes, offset, width, value) {
		if (width === 8) bytes['writeBigUInt64' + endian](BigInt(value), offset)
		else bytes['writeUInt' + endian](value, offset, width)
	}
	const version = uint(header, 2, 2)
	const big = version === 43
	if (version !== 42 && !(big && uint(header, 4, 2) === 8 && uint(header, 6, 2) === 0)) {
		throw new Error('Unsupported TIFF header')
	}
	const word = big ? 8 : 4
	const countWidth = big ? 8 : 2
	const headerSize = big ? 16 : 8
	const entrySize = 4 + 2 * word
	const first = big ? uint(await read(8, 8), 0, 8) : uint(header, 4, 4)
	const count = uint(await read(first, countWidth), 0, countWidth)
	// Tag IDs are 16-bit. A single directory cannot contain more unique tags.
	if (count > 65536) throw new Error('Invalid TIFF directory size')
	const directory = await read(first + countWidth, count * entrySize)
	const entries = new Map()
	for (let pos = 0; pos < directory.length; pos += entrySize) {
		const tag = uint(directory, pos, 2)
		if (!rasterTags.has(tag)) continue
		const type = uint(directory, pos + 2, 2)
		const width = fieldWidths[type]
		if (!width) throw new Error('Unsupported TIFF raster tag type')
		const n = uint(directory, pos + 4, word)
		const length = n * width
		const field = pos + 4 + word
		const value =
			length <= word
				? directory.subarray(field, field + length)
				: await read(uint(directory, field, word), length)
		entries.set(tag, { tag, type, width, n, value })
	}
	const tiled = entries.has(324)
	const offsets = entries.get(tiled ? 324 : 273)
	const counts = entries.get(tiled ? 325 : 279)
	if (
		!offsets?.n ||
		offsets.n !== counts?.n ||
		![3, 4, 16].includes(offsets.type) ||
		![3, 4, 16].includes(counts.type)
	) {
		throw new Error('Missing or invalid TIFF strip/tile offsets and byte counts')
	}

	const segments = []
	for (let i = 0; i < offsets.n; i++) {
		const offset = uint(offsets.value, i * offsets.width, offsets.width)
		const length = uint(counts.value, i * counts.width, counts.width)
		checkRange(offset, length)
		segments.push({ offset, length })
	}
	// Relocated offsets may no longer fit a source SHORT.
	Object.assign(offsets, {
		type: big ? 16 : 4,
		width: word,
		value: Buffer.alloc(offsets.n * word)
	})
	const alignment = big ? 8 : 2
	const align = (n) => Math.ceil(n / alignment) * alignment
	let end = headerSize + countWidth + entries.size * entrySize + word
	for (const entry of entries.values()) {
		if (entry.value.length > word) {
			entry.position = align(end)
			end = entry.position + entry.value.length
		}
	}
	const metadata = Buffer.alloc(align(end))
	header.copy(metadata)
	put(metadata, big ? 8 : 4, word, headerSize)
	put(metadata, headerSize, countWidth, entries.size)
	let pixelPosition = metadata.length
	for (const [i, segment] of segments.entries()) {
		put(offsets.value, i * word, word, segment.length ? pixelPosition : 0)
		pixelPosition += segment.length
	}
	let pos = headerSize + countWidth
	for (const entry of entries.values()) {
		put(metadata, pos, 2, entry.tag)
		put(metadata, pos + 2, 2, entry.type)
		put(metadata, pos + 4, word, entry.n)
		const field = pos + 4 + word
		if (entry.position !== undefined) put(metadata, field, word, entry.position)
		entry.value.copy(metadata, entry.position ?? field)
		pos += entrySize
	}
	return { metadata, segments }
}
