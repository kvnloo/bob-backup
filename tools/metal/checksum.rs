// Use the system zlib for PNG and ZIP checksums, keeping Bob's exact DEFLATE stream.
#[link(name = "z")]
extern "C" {
    fn crc32_z(crc: usize, data: *const u8, len: usize) -> usize;
    fn adler32_z(adler: usize, data: *const u8, len: usize) -> usize;
}

pub(super) fn crc_table() {}

pub(super) fn crc(_: &(), data: &[u8]) -> u32 {
    // SAFETY: zlib reads only the supplied slice and retains no pointer.
    unsafe { crc32_z(0, data.as_ptr(), data.len()) as u32 }
}

pub fn adler(data: &[u8]) -> u32 {
    // SAFETY: as for crc32_z.
    unsafe { adler32_z(1, data.as_ptr(), data.len()) as u32 }
}

#[test]
fn checksums_match_bob() {
    let table = super::bob_crc_table();
    let data: Vec<_> = (0..65537).map(|i| i as u8).collect();
    for n in [0, 1, 7, 8, 15, 16, 5552, 5553, data.len()] {
        assert_eq!(crc(&(), &data[..n]), super::bob_crc(&table, &data[..n]));
        assert_eq!(adler(&data[..n]), super::bob_adler(&data[..n]));
    }
    // Start the next all-white block with the largest possible first sum.
    let mut data = [255; 2 * 5552 + 1];
    data[..5295].fill(0);
    data[5295] = 239;
    assert_eq!(adler(&data), super::bob_adler(&data));
}

#[test]
fn png_interleaves_alpha_and_resets_the_filter_per_row() {
    let rgb = vec![1, 2, 3, 0, 4, 3, 8, 7, 6, 8, 7, 6];
    let png = super::png(2, 2, &rgb, &[255, 0, 3, 5]);
    let data = png.windows(4).position(|s| s == b"IDAT").unwrap() + 4;
    assert_eq!(crate::uv::inflate(&png[data..], 18),
        [1, 1, 2, 3, 255, 255, 2, 0, 1, 1, 8, 7, 6, 3, 0, 0, 0, 2]);
}

#[test]
fn deflate_wraps_the_history_window() {
    let block: Vec<_> = (0..32768).map(|i| crate::math::hash32(i) as u8).collect();
    let data = block.repeat(3);
    let z = super::deflate(&data, vec![0x78, 1]);
    assert!(z.len() < 2 * block.len());
    assert_eq!(crate::uv::inflate(&z, data.len()), data);
}
