//! File tags: `TrackTags` and how the container's metadata is read into it.

/// Container/stream metadata tags (ID3v2, Vorbis comments, etc.) read straight
/// from an audio file.
///
/// Populated only by `analyze_file`/`analyze_batch` when the `"tags"` feature is
/// requested (`features=["tags"]` or Full mode); always `None` otherwise and for
/// `analyze_signal` (a bare signal has no container to read). Each field is
/// `Some` only when the file actually carries that tag.
///
/// Tags are read from **symphonia-decoded** containers (FLAC/Vorbis comments,
/// MP3/AAC ID3v2, MP4, etc.). WAV tries the native WAV reader first (when the
/// `native-wav` feature is enabled and `SONARA_WAV_DECODER` is not set to
/// `symphonia`) and falls back to Symphonia 0.6 when needed. Neither WAV path
/// exposes tags, so a `.wav` input always yields `None` here.
///
/// Note: `genre` here is the *file's* metadata genre string (e.g. "Electronic").
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrackTags {
    /// Track title (`TrackTitle`).
    pub title: Option<String>,
    /// Track artist (`Artist`).
    pub artist: Option<String>,
    /// Album name (`Album`).
    pub album: Option<String>,
    /// Genre string as stored in the file (`Genre`).
    pub genre: Option<String>,
    /// Release year of *this* file/edition, derived from the leading 4 digits of
    /// the first parseable `Date`/`ReleaseDate` tag (there is no dedicated year
    /// tag). On a reissue or compilation this is the reissue date — see
    /// [`original_year`](Self::original_year) for the original release year.
    pub year: Option<u32>,
    /// Original release year, from the original-release-date tags: ID3v2.4
    /// `TDOR`, ID3v2.3 `TORY`, `TXXX` frames named `originalyear`, or Vorbis
    /// `ORIGINALDATE`/`ORIGINALYEAR` (parsed to its leading 4 digits). `None`
    /// when the file carries no such tag — there is no fallback to `year`.
    ///
    /// Consumers doing era reasoning should prefer `original_year` over `year`
    /// when it is present: on reissues/compilations `year` is the reissue date
    /// while `original_year` is the true original release year.
    pub original_year: Option<u32>,
    /// Track number (`TrackNumber`); the leading integer of values like
    /// `"3"` or `"3/12"`.
    pub track_no: Option<u32>,
}

/// Merge all metadata revisions currently queued on a format reader.
pub(super) fn merge_format_metadata(
    format: &mut dyn symphonia::core::formats::FormatReader,
    track_id: u32,
    tags: &mut TrackTags,
) {
    let mut metadata = format.metadata();
    let mut revisions = Vec::new();
    loop {
        let mut revision_tags = TrackTags::default();
        {
            let Some(revision) = metadata.current() else {
                break;
            };
            merge_tags(&mut revision_tags, &revision.media.tags);
            for per_track in &revision.per_track {
                if per_track.track_id == u64::from(track_id) {
                    merge_tags(&mut revision_tags, &per_track.metadata.tags);
                }
            }
        }
        revisions.push(revision_tags);
        if metadata.pop().is_none() {
            break;
        }
    }

    // Symphonia queues revisions oldest-first. Prefer the newest revision
    // (for example, leading ID3v2 over trailing ID3v1), then let older
    // revisions fill only fields the newer metadata did not provide.
    for revision_tags in revisions.into_iter().rev() {
        merge_track_tags(tags, revision_tags);
    }
}

/// Fill still-empty fields from one already-normalized metadata revision.
fn merge_track_tags(target: &mut TrackTags, source: TrackTags) {
    if target.title.is_none() {
        target.title = source.title;
    }
    if target.artist.is_none() {
        target.artist = source.artist;
    }
    if target.album.is_none() {
        target.album = source.album;
    }
    if target.genre.is_none() {
        target.genre = source.genre;
    }
    if target.year.is_none() {
        target.year = source.year;
    }
    if target.original_year.is_none() {
        target.original_year = source.original_year;
    }
    if target.track_no.is_none() {
        target.track_no = source.track_no;
    }
}

/// Fill any still-empty [`TrackTags`] fields from a slice of symphonia `Tag`s.
///
/// First value per field wins (so calling this on the probe metadata first,
/// then container metadata, prefers the probe source). `year` is derived from
/// the leading 4 digits of the first parseable `Date`/`ReleaseDate` (the
/// file/edition date); `original_year` from `OriginalDate` or a raw
/// original-release-date key (see [`is_original_date_key`]); `track_no` from
/// the leading integer of `TrackNumber`. The `year`/`original_year` split is
/// deliberate: reissues carry the reissue date in `Date` and the true original
/// date in the original-release-date tags.
fn merge_tags(t: &mut TrackTags, tags: &[symphonia::core::meta::Tag]) {
    use symphonia::core::meta::StandardTag;

    for tag in tags {
        // Typed standard-tag mapping (preferred when Symphonia recognized it).
        if let Some(std_tag) = tag.std.as_ref() {
            match std_tag {
                StandardTag::TrackTitle(value) => set_str(&mut t.title, value),
                StandardTag::Artist(value) => set_str(&mut t.artist, value),
                StandardTag::Album(value) => set_str(&mut t.album, value),
                StandardTag::Genre(value) => set_str(&mut t.genre, value),
                // ID3 `TDAT` (`TDA` in 2.2) is the day and the month (`DDMM`), without a year.
                StandardTag::RecordingDate(value) | StandardTag::ReleaseDate(value)
                    if !matches!(tag.raw.key.as_str(), "TDAT" | "TDA") =>
                {
                    set_year(&mut t.year, value)
                }
                StandardTag::RecordingYear(value) | StandardTag::ReleaseYear(value) => {
                    if t.year.is_none() {
                        t.year = Some(u32::from(*value));
                    }
                }
                StandardTag::OriginalRecordingDate(value)
                | StandardTag::OriginalReleaseDate(value) => set_year(&mut t.original_year, value),
                StandardTag::OriginalRecordingYear(value)
                | StandardTag::OriginalReleaseYear(value) => {
                    if t.original_year.is_none() {
                        t.original_year = Some(u32::from(*value));
                    }
                }
                StandardTag::TrackNumber(value) if t.track_no.is_none() => {
                    t.track_no = u32::try_from(*value).ok();
                }
                _ => {}
            }
        }

        // Raw-key fallback for original-release-date tags symphonia may not
        // standardize (e.g. a `TXXX` frame named `originalyear`, a legacy `TORY`).
        if t.original_year.is_none() && is_original_date_key(&tag_name(&tag.raw)) {
            set_year(&mut t.original_year, &tag.raw.value.to_string());
        }
    }
}

/// The name of a raw tag: its key, or the description of an ID3 `TXXX` (user
/// text, `TXX` in 2.2) frame, which Symphonia keeps in the first sub-field.
fn tag_name(raw: &symphonia::core::meta::RawTag) -> String {
    match raw.sub_fields.as_deref() {
        Some([description, ..]) if matches!(raw.key.as_str(), "TXXX" | "TXX") => {
            description.value.to_string()
        }
        _ => raw.key.clone(),
    }
}

/// True if a tag name denotes an original-release-date field that symphonia
/// may not map to `StandardTagKey::OriginalDate`: `originalyear`,
/// `originaldate`, `tory` or `tdor` in any case.
fn is_original_date_key(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(lower.as_str(), "originalyear" | "originaldate" | "tory" | "tdor")
}

/// Set `slot` to the parsed leading-4-digit year of the tag value if not
/// already set.
fn set_year(slot: &mut Option<u32>, value: &str) {
    if slot.is_none() {
        if let Some(y) = parse_year(value) {
            *slot = Some(y);
        }
    }
}

/// Set `slot` to the tag's string value if not already set and non-empty.
fn set_str(slot: &mut Option<String>, value: &str) {
    if slot.is_none() {
        let s = value.trim();
        if !s.is_empty() {
            *slot = Some(s.to_string());
        }
    }
}

/// Parse the leading 4-digit year out of a date string (e.g. "2024",
/// "2024-05-01", "2024/05").
fn parse_year(s: &str) -> Option<u32> {
    let digits: String = s
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.len() == 4 {
        digits.parse().ok()
    } else {
        None
    }
}

/// Parse the leading integer of a track-number string (e.g. "3" or "3/12").
#[cfg(test)]
fn parse_leading_u32(s: &str) -> Option<u32> {
    let digits: String = s
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_year_and_track() {
        assert_eq!(parse_year("2024"), Some(2024));
        assert_eq!(parse_year("2024-05-01"), Some(2024));
        assert_eq!(parse_year("24"), None);
        assert_eq!(parse_year(""), None);
        assert_eq!(parse_leading_u32("3"), Some(3));
        assert_eq!(parse_leading_u32("3/12"), Some(3));
        assert_eq!(parse_leading_u32(""), None);
    }

    #[test]
    fn test_is_original_date_key() {
        // Bare frame/key names, any case.
        assert!(is_original_date_key("TORY"));
        assert!(is_original_date_key("TDOR"));
        assert!(is_original_date_key("ORIGINALDATE"));
        assert!(is_original_date_key("originalyear"));
        assert!(is_original_date_key("OriginalYear"));
        // Non-matches.
        assert!(!is_original_date_key("date"));
        assert!(!is_original_date_key("year"));
        assert!(!is_original_date_key("TYER"));
        assert!(!is_original_date_key("comment"));
    }

    /// Build a `Tag` with a raw key and no standard tag.
    fn raw_tag(key: &str, val: &str) -> symphonia::core::meta::Tag {
        symphonia::core::meta::Tag::new_from_parts(key, val, None)
    }

    #[test]
    fn test_merge_tags_year_original_year_split() {
        use std::sync::Arc;
        use symphonia::core::meta::{StandardTag, Tag};
        // ReleaseDate is the (reissue) file year; OriginalReleaseDate is the original year.
        let tags = vec![
            Tag::new_from_parts(
                "",
                "2024",
                Some(StandardTag::ReleaseDate(Arc::new("2024".to_string()))),
            ),
            Tag::new_from_parts(
                "",
                "1969-08-15",
                Some(StandardTag::OriginalReleaseDate(Arc::new(
                    "1969-08-15".to_string(),
                ))),
            ),
        ];
        let mut t = TrackTags::default();
        merge_tags(&mut t, &tags);
        assert_eq!(t.year, Some(2024));
        assert_eq!(t.original_year, Some(1969));
    }

    /// The years read from an MP3 file whose ID3 tag holds `frames` (id, text): version 2.3,
    /// or 2.2 when the ids have three letters.
    fn years_of_mp3(name: &str, frames: &[(&str, &str)]) -> (Option<u32>, Option<u32>) {
        let v22 = frames[0].0.len() == 3;
        let mut body = Vec::new();
        for (id, text) in frames {
            let size = (text.len() as u32 + 1).to_be_bytes();
            body.extend_from_slice(id.as_bytes());
            body.extend_from_slice(if v22 { &size[1..] } else { &size });
            body.extend_from_slice(if v22 { &[] } else { &[0, 0] }); // flags
            body.push(0); // ISO-8859-1
            body.extend_from_slice(text.as_bytes());
        }
        let mut bytes = vec![b'I', b'D', b'3', if v22 { 2 } else { 3 }, 0, 0];
        bytes.extend((0..4).rev().map(|i| ((body.len() >> (7 * i)) & 0x7F) as u8));
        bytes.extend_from_slice(&body);
        let audio = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/corrupt.mp3");
        bytes.extend_from_slice(&std::fs::read(audio).unwrap());

        let dir = std::env::temp_dir().join("sonara_id3_years_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let loaded = crate::core::audio::load_with_tags(&path, 22_050, true, 0.0, 0.0, true);
        let tags = loaded.unwrap().2.expect("tags requested");
        (tags.year, tags.original_year)
    }

    #[test]
    fn test_day_and_month_of_id3_are_not_a_year() {
        let both = years_of_mp3("tdat-tyer.mp3", &[("TDAT", "1508"), ("TYER", "2003")]);
        assert_eq!(both, (Some(2003), None));
        assert_eq!(years_of_mp3("tdat.mp3", &[("TDAT", "1508")]), (None, None));
        let v22 = years_of_mp3("tda-tye.mp3", &[("TDA", "1508"), ("TYE", "2003")]);
        assert_eq!(v22, (Some(2003), None));
    }

    #[test]
    fn test_original_year_from_txxx_frames() {
        for (name, id, text) in [
            ("year.mp3", "TXXX", "originalyear\u{0}1969"),
            ("date.mp3", "TXXX", "ORIGINALDATE\u{0}1969-08-15"),
            ("v22.mp3", "TXX", "originalyear\u{0}1969"),
        ] {
            assert_eq!(years_of_mp3(name, &[(id, text)]), (None, Some(1969)), "{name}");
        }
        let other = years_of_mp3("other.mp3", &[("TXXX", "comment\u{0}1969")]);
        assert_eq!(other, (None, None));
    }

    #[test]
    fn test_merge_tags_no_original_year_is_none() {
        use std::sync::Arc;
        use symphonia::core::meta::{StandardTag, Tag};
        // A file with only a plain Date tag → original_year stays None.
        let tags = vec![Tag::new_from_parts(
            "",
            "2024",
            Some(StandardTag::ReleaseDate(Arc::new("2024".to_string()))),
        )];
        let mut t = TrackTags::default();
        merge_tags(&mut t, &tags);
        assert_eq!(t.year, Some(2024));
        assert_eq!(t.original_year, None);
    }

    #[test]
    fn test_merge_tags_original_year_first_wins() {
        use std::sync::Arc;
        use symphonia::core::meta::{StandardTag, Tag};
        // First parseable original-date value wins over later ones.
        let tags = vec![
            Tag::new_from_parts(
                "",
                "1969",
                Some(StandardTag::OriginalReleaseDate(Arc::new(
                    "1969".to_string(),
                ))),
            ),
            raw_tag("ORIGINALYEAR", "1987"),
        ];
        let mut t = TrackTags::default();
        merge_tags(&mut t, &tags);
        assert_eq!(t.original_year, Some(1969));
    }
}
