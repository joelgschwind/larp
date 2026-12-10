//! Hands the redrawn icon movie to the title.
//!
//! The UI runtime asks one title function, through a pointer, for the address
//! of every movie it loads. [`install`] puts [`movie_address`] in that
//! pointer. The streaming store hands a movie over as an address in memory;
//! when that movie is the icon movie, a redrawn copy is kept. A movie that
//! later loads the icon movie by name is answered with the copy's address;
//! one that asks while the copy is still being drawn gets the original.
//! Nothing else about a request changes.
//!
//! The copy carries every look, each under its own class names. A second
//! hook ([`class_lookup`]) answers the title's lookup of an icon class with a
//! live icon that holds all the looks and shows the one [`Pick`] gives now,
//! so prompts already on screen follow the last device used.

use std::cell::OnceCell;
use std::ffi::{CString, c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use larp_formats::gfx;
use larp_loader::{LoadedImage, SlotError};

use super::{
    HookOffsets, ICON_CLASS, LIVE_PLATFORM, LOOK_MARKERS, LOOK_PROBE, Refusal, Style, font::Fonts,
    icon_class, icon_number, with_every_look,
};

/// The size of the buffer a string's text is read into: text of 511 bytes
/// and its NUL at most.
const TEXT_BUFFER_BYTES: usize = 512;
/// The largest movie copied: the icon movie is 28 KB (Series 1.0.2.1), and
/// a larger one costs a copy and a parse on the loading thread for nothing.
const LARGEST_MOVIE_BYTES: usize = 256 << 10;
/// The most distinct icon movies served in one run; the title has one.
const MOST_MADE: usize = 8;
/// The most places in the store remembered at once; the oldest go first.
const MOST_STORED: usize = 64;
/// A UI runtime string is a pointer to a block, with flags in these bits
/// (seen in the strings the title passes, Series 1.0.2.1).
const STRING_FLAG_MASK: usize = 3;
/// Where the text starts in a string's block, after a size and a count
/// (seen there too).
const STRING_TEXT_OFFSET_BYTES: usize = 12;

/// A UI runtime string: a pointer to a block, with flags in its low bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct UiString(usize);

/// The start of what the UI runtime passes to describe the movie it wants:
/// the kind of request and the movie's name. The parent's path follows, and
/// is not read.
#[repr(C)]
struct Location {
    kind: u32,
    name: UiString,
}

const _: () = assert!(offset_of!(Location, kind) == 0 && offset_of!(Location, name) == 8);

/// The requests the hook acts on, by the kind the record names (seen in the
/// title's requests while its first screen loads, Series 1.0.2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    /// Kind 0: the streaming store has just read the movie into memory.
    HandedOver,
    /// Kind 3: a movie loads another movie by name.
    LoadedByAMovie,
}

impl TryFrom<u32> for Request {
    type Error = u32;

    fn try_from(kind: u32) -> Result<Self, u32> {
        match kind {
            0 => Ok(Self::HandedOver),
            3 => Ok(Self::LoadedByAMovie),
            other => Err(other),
        }
    }
}

type BuildAddress = unsafe extern "system" fn(*mut c_void, *mut UiString, *const Location);
type AssignString = unsafe extern "system" fn(*mut UiString, *const c_char);

/// Picks what the prompts show now: `None` for the title's own Xbox pictures.
pub type Pick = Box<dyn Fn() -> Option<Style> + Send + Sync>;

/// The title's own functions, the styles the icon movie is redrawn in and
/// what picks among them; set once, before the pointer is replaced.
struct Title {
    build_address: BuildAddress,
    assign_string: AssignString,
    styles: Vec<Style>,
    pick: Pick,
}

static TITLE: OnceLock<Title> = OnceLock::new();

/// A look's place in [`Copies`] and [`LOOK_MARKERS`].
fn look_index(look: Option<Style>) -> usize {
    match look {
        None => 0,
        Some(Style::KeyCaps) => 1,
        Some(Style::PlayStation) => 2,
    }
}

/// The look last logged ([`look_index`]), so that each change is logged once.
static LOGGED: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Logs what the title loads the icon movie with, when it changed.
fn log_choice(look: Option<Style>) {
    if LOGGED.swap(look_index(look), Ordering::Relaxed) == look_index(look) {
        return;
    }
    match look {
        None => tracing::info!("prompts: the title loads the icon movie with its Xbox pictures"),
        Some(Style::KeyCaps) => tracing::info!("prompts: the title loads the icon movie with key caps"),
        Some(Style::PlayStation) => {
            tracing::info!("prompts: the title loads the icon movie with PlayStation symbols");
        }
    }
}

/// Warnings logged once each, however often their cause comes back.
#[derive(Clone, Copy, Debug)]
enum Warning {
    Unreadable,
    NothingDrawn,
    TooManyMovies,
    NoAlternates,
}

fn warn_once(warning: Warning) {
    static WARNED: AtomicU8 = AtomicU8::new(0);
    let bit = 1 << warning as u8;
    if WARNED.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    match warning {
        Warning::NoAlternates => tracing::warn!(
            ?warning,
            "prompts: icons on screen change look only when the icon movie loads again"
        ),
        _ => tracing::warn!(?warning, "prompts: the icon movie keeps its gamepad pictures"),
    }
}

/// Our copies of an icon movie, by the look its own icon classes show
/// ([`look_index`]); the title's own look is always there. A copy is never
/// freed: the title may read it for as long as it runs.
type Copies = [Option<&'static [u8]>; 3];

/// Where the store keeps an icon movie we serve copies of.
struct Stored {
    tag: String,
    address: usize,
    len: usize,
    copies: Copies,
}

struct Kept {
    /// Each distinct icon movie and its copies: made once, or `None` when it
    /// could not be drawn in any style.
    made: Vec<(Box<[u8]>, Option<Copies>)>,
    stored: Vec<Stored>,
}

/// Held only to look up or change an entry: never across a call into the
/// title, a redraw or a log line.
static KEPT: Mutex<Kept> = Mutex::new(Kept { made: Vec::new(), stored: Vec::new() });

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Why the hook was not placed.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    #[error("the pointer does not lead to code of the image")]
    NotATitlePointer,
    #[error("the hook is already placed")]
    AlreadyPlaced,
    #[error(transparent)]
    Slot(#[from] SlotError),
}

/// Replaces the title's movie address pointer with [`movie_address`], which
/// answers each load of the icon movie with it redrawn in the style `pick`
/// gives then, one of `styles`; the title's own movie when `pick` gives
/// none or a style not in `styles`. The pointer is read and checked, and
/// the title's functions kept, before it is written.
///
/// # Safety
///
/// `image` is the mapped and bound image of the build `offsets` belong to,
/// and no title thread runs yet.
pub unsafe fn install(
    image: &LoadedImage,
    offsets: HookOffsets,
    styles: Vec<Style>,
    pick: Pick,
) -> Result<(), Refused> {
    let assign_string = image.code_address(offsets.string_assign.0)?;
    let slot = offsets.movie_address_builder.0;
    // SAFETY: no title thread runs, per the caller.
    let build_address = unsafe { image.read_pointer(slot) }?;
    let builder_offset = build_address
        .checked_sub(image.base())
        .and_then(|offset| u32::try_from(offset).ok())
        .ok_or(Refused::NotATitlePointer)?;
    if image.code_address(builder_offset).is_err() {
        return Err(Refused::NotATitlePointer);
    }
    // SAFETY: both addresses are code of the build the offsets belong to,
    // checked to lie in its code sections, and the types are those
    // functions' arguments.
    let title = unsafe {
        Title {
            build_address: std::mem::transmute::<usize, BuildAddress>(build_address),
            assign_string: std::mem::transmute::<usize, AssignString>(assign_string),
            styles,
            pick,
        }
    };
    TITLE.set(title).map_err(|_| Refused::AlreadyPlaced)?;
    let hook: BuildAddress = movie_address;
    // SAFETY: no title thread runs, per the caller.
    unsafe { image.write_pointer(slot, hook as usize) }?;
    // Without the lookup hook, prompts follow the last device used only
    // from the icon movie's next load.
    let lookup = class_lookup as ClassLookup as usize;
    let placed = image.code_address(offsets.class_lookup.0).map_err(|e| e.to_string()).and_then(|at| {
        // SAFETY: the start of the lookup in the build the offsets belong
        // to, whose first bytes are checked against the entry, which holds
        // whole instructions with no relative operand; no title thread
        // runs, per the caller.
        unsafe { larp_loader::detour(at, offsets.class_lookup_entry, &[], lookup, &CLASS_LOOKUP) }
            .map_err(|e| e.to_string())
    });
    if let Err(error) = placed {
        tracing::warn!(%error, "prompts: icons on screen change look only when the icon movie loads again");
    }
    Ok(())
}

/// A movie in memory, as the title's address text names it:
/// `memory:$<address, hex>,<length>,<number>:<tag>`.
#[derive(Debug, PartialEq, Eq)]
struct InMemory<'a> {
    address: usize,
    len: usize,
    tag: &'a str,
}

impl<'a> InMemory<'a> {
    /// `None` when the text names no movie, or one shorter than a movie's
    /// header or larger than this module copies.
    fn parse(text: &'a str) -> Option<Self> {
        let (fields, tag) = text.strip_prefix("memory:$")?.split_once(':')?;
        let mut fields = fields.split(',');
        let address = usize::from_str_radix(fields.next()?, 16).ok()?;
        let len: usize = fields.next()?.parse().ok()?;
        (address != 0 && (gfx::HEADER_BYTES..=LARGEST_MOVIE_BYTES).contains(&len)).then_some(Self {
            address,
            len,
            tag,
        })
    }
}

/// The address text for one of our movies, tagged with the name the movie
/// was asked for by. With the store's own tag in the text instead, the
/// title's screen stayed black (Series 1.0.2.1, measured).
fn address_text(movie: &[u8], name: &str) -> Option<CString> {
    CString::new(format!(
        "memory:${:016X},{},0:darner:{name}",
        movie.as_ptr().addr(),
        movie.len()
    ))
    .ok()
}

/// The text of a UI runtime string, read into a buffer of our own.
struct UiText {
    bytes: [u8; TEXT_BUFFER_BYTES],
    len: usize,
}

impl UiText {
    fn as_str(&self) -> &str {
        self.bytes
            .get(..self.len)
            .and_then(|text| std::str::from_utf8(text).ok())
            .unwrap_or_default()
    }

    /// The text of `string`. `None` when it is empty, does not fit the
    /// buffer with its NUL, or is not UTF-8.
    ///
    /// # Safety
    ///
    /// `string` is a live UI runtime string that no other thread changes.
    unsafe fn read(string: UiString) -> Option<Self> {
        let block = string.0 & !STRING_FLAG_MASK;
        if block == 0 {
            return None;
        }
        let from = block.checked_add(STRING_TEXT_OFFSET_BYTES)? as *const u8;
        let mut text = Self {
            bytes: [0; TEXT_BUFFER_BYTES],
            len: 0,
        };
        for at in 0..TEXT_BUFFER_BYTES {
            // SAFETY: the text ends in a NUL, and the read stops at it.
            let byte = unsafe { from.add(at).read() };
            if byte == 0 {
                text.len = at;
                let valid = std::str::from_utf8(text.bytes.get(..at)?).is_ok();
                return (valid && at > 0).then_some(text);
            }
            *text.bytes.get_mut(at)? = byte;
        }
        None
    }
}

/// A copy of the movie at `memory`; `None` when its header does not name
/// an uncompressed movie of that length.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn copy_of(memory: &InMemory) -> Option<Box<[u8]>> {
    let from = memory.address as *const u8;
    // SAFETY: the first bytes of the ones the title names; `InMemory`
    // names at least a header's worth.
    let header = unsafe { from.cast::<[u8; gfx::HEADER_BYTES]>().read_unaligned() };
    if !gfx::names_movie(&header, memory.len) {
        return None;
    }
    let mut copy = Vec::with_capacity(memory.len);
    // SAFETY: the title names these bytes, and the copy has room for them;
    // they are copied, since the store reuses its buffer.
    unsafe {
        from.copy_to_nonoverlapping(copy.as_mut_ptr(), memory.len);
        copy.set_len(memory.len);
    }
    Some(copy.into_boxed_slice())
}

/// The icon movie `original` in its own look and in each of `styles` it can
/// be drawn in. `None` when it is not the icon movie.
fn drawn(original: &[u8], styles: &[Style]) -> Option<Vec<(Option<Style>, Vec<u8>)>> {
    let fonts = OnceCell::new();
    let glyph = |character| fonts.get_or_init(Fonts::open).glyph(character);
    let mut looks = vec![(None, original.to_vec())];
    for &style in styles {
        match style.redraw(original, &glyph) {
            Ok(movie) => {
                match style {
                    Style::KeyCaps => tracing::info!(
                        bytes = movie.len(),
                        "prompts: key caps drawn into the icon movie"
                    ),
                    Style::PlayStation => tracing::info!(
                        bytes = movie.len(),
                        "prompts: PlayStation symbols drawn into the icon movie"
                    ),
                }
                looks.push((Some(style), movie));
            }
            // No other style makes it the icon movie.
            Err(Refusal::NotIconMovie) => return None,
            Err(Refusal::Unreadable) => warn_once(Warning::Unreadable),
            Err(Refusal::NothingDrawn) => warn_once(Warning::NothingDrawn),
        }
    }
    Some(looks)
}

/// The copies served of `original`, made once for each distinct icon movie;
/// `None` when it is not one, or could not be drawn in any of `styles`.
fn copies_of(original: Box<[u8]>, styles: &[Style]) -> Option<Copies> {
    let made_before =
        |kept: &Kept| kept.made.iter().find(|(movie, _)| *movie == original).map(|&(_, copies)| copies);
    if let Some(copies) = made_before(&kept()) {
        return copies;
    }
    let mut looks = drawn(&original, styles)?;
    let mut live = 0;
    if looks.len() > 1 {
        match with_every_look(&looks) {
            Ok((movies, numbers)) => {
                live = numbers;
                for ((_, look), movie) in looks.iter_mut().zip(movies) {
                    *look = movie;
                }
            }
            // Served as drawn, each with its own look alone.
            Err(_) => warn_once(Warning::NoAlternates),
        }
    }
    let mut kept = kept();
    // Another thread may have been handed the same movie meanwhile.
    if let Some(copies) = made_before(&kept) {
        return copies;
    }
    if kept.made.len() >= MOST_MADE {
        drop(kept);
        warn_once(Warning::TooManyMovies);
        return None;
    }
    let copies = (looks.len() > 1).then(|| {
        let mut copies = Copies::default();
        for (look, movie) in looks {
            copies[look_index(look)] = Some(Box::leak(movie.into_boxed_slice()));
        }
        copies
    });
    kept.made.push((original, copies));
    drop(kept);
    if live != 0 {
        LIVE_ICONS.fetch_or(live, Ordering::Relaxed);
        tracing::info!(
            "prompts: the icon movie carries every look, for the prompts to follow the last device used"
        );
    }
    copies
}

/// Keeps the copies of the movie at `memory` when it is the icon movie, and
/// forgets what the store kept under its tag before.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn keep(memory: &InMemory, styles: &[Style]) {
    // SAFETY: forwarded from the caller.
    let original = unsafe { copy_of(memory) };
    let copies = original.and_then(|original| copies_of(original, styles));
    let mut kept = kept();
    kept.stored.retain(|stored| stored.tag != memory.tag);
    let Some(copies) = copies else {
        return;
    };
    if kept.stored.len() >= MOST_STORED {
        kept.stored.remove(0);
    }
    kept.stored.push(Stored {
        tag: memory.tag.to_owned(),
        address: memory.address,
        len: memory.len,
        copies,
    });
}

/// The copies of the movie the store keeps at `memory`.
fn served(memory: &InMemory) -> Option<Copies> {
    kept()
        .stored
        .iter()
        .find(|stored| {
            stored.tag == memory.tag && stored.address == memory.address && stored.len == memory.len
        })
        .map(|stored| stored.copies)
}

/// Answers a movie that loads the icon movie by name with our copy whose
/// own icon classes show the look picked now (the title's Xbox pictures
/// when the look picked was not drawn).
fn serve(title: &Title, out: *mut UiString, name: UiString, memory: &InMemory) {
    let Some(copies) = served(memory) else {
        return;
    };
    let look = (title.pick)().filter(|&style| copies[look_index(Some(style))].is_some());
    let Some(movie) = copies[look_index(look)] else {
        return;
    };
    // SAFETY: the name in the caller's record, owned by the caller.
    let Some(text) =
        unsafe { UiText::read(name) }.and_then(|name| address_text(movie, name.as_str()))
    else {
        return;
    };
    // SAFETY: the title's own string assignment on the answer string, the
    // way the title's function has just assigned it; the text is copied.
    unsafe { (title.assign_string)(out, text.as_ptr()) };
    log_choice(look);
}

/// The title's movie address function, with the icon movie's address
/// replaced by our copy's.
///
/// The UI runtime calls it from any thread that loads a movie. It takes the
/// [`KEPT`] lock to look up or change an entry, and redraws a movie the
/// store hands over outside it.
extern "system" fn movie_address(this: *mut c_void, out: *mut UiString, location: *const Location) {
    let Some(title) = TITLE.get() else {
        return;
    };
    // SAFETY: the title's own function with the title's own arguments.
    unsafe { (title.build_address)(this, out, location) };
    if out.is_null() || location.is_null() {
        return;
    }
    // SAFETY: the caller's record and its answer string, which the caller
    // owns for this call.
    let (Location { kind, name }, answer) =
        unsafe { (location.read_unaligned(), out.read_unaligned()) };
    let Ok(request) = Request::try_from(kind) else {
        return;
    };
    // SAFETY: the answer the title has just assigned, owned by the caller.
    let Some(answer) = (unsafe { UiText::read(answer) }) else {
        return;
    };
    let Some(memory) = InMemory::parse(answer.as_str()) else {
        return;
    };
    match request {
        // SAFETY: the store has just read the movie into the bytes it names.
        Request::HandedOver => unsafe { keep(&memory, &title.styles) },
        Request::LoadedByAMovie => serve(title, out, name, &memory),
    }
}

/// The numbers of the icons the movies served have a live class for, as bits;
/// none until one is made.
static LIVE_ICONS: AtomicU64 = AtomicU64::new(0);

/// The live class name of each icon number, made once.
fn live_names() -> &'static [Box<[u8]>] {
    static NAMES: OnceLock<Vec<Box<[u8]>>> = OnceLock::new();
    NAMES.get_or_init(|| {
        (0..u64::BITS)
            .map(|number| icon_class(LIVE_PLATFORM, number).into_boxed_slice())
            .collect()
    })
}

/// The class to look up in place of `name`: an icon class of the title's
/// becomes that icon's live class, which shows every look, when a movie
/// served has it; the live icons' probe becomes the marker of the look picked
/// now.
fn redirected(name: &[u8]) -> Option<&'static [u8]> {
    if name == LOOK_PROBE {
        let look = TITLE.get().and_then(|title| (title.pick)());
        return Some(LOOK_MARKERS[look_index(look)]);
    }
    name.strip_prefix(ICON_CLASS)?;
    let number = icon_number(name).filter(|&number| number < u64::BITS)?;
    if LIVE_ICONS.load(Ordering::Relaxed) & (1 << number) == 0 {
        return None;
    }
    live_names().get(usize::try_from(number).ok()?).map(|name| &**name)
}

/// `ApplicationDomain.getDefinition` as it was.
static CLASS_LOOKUP: AtomicUsize = AtomicUsize::new(0);

type ClassLookup = unsafe extern "system" fn(usize, usize, *mut u32, *const u8, u32);

/// A UI runtime value, as the lookup answers: its kind in the low 5 bits of
/// the first word, an object's pointer at +0x10.
const VALUE_KIND_MASK: u32 = 0x1F;
const VALUE_OBJECT: u32 = 0xC;
const VALUE_OBJECT_OFFSET_WORDS: usize = 4;

/// Whether the lookup's answer at `out` is a class it found: an object
/// with a pointer. Anything else (a null object, another kind of value)
/// counts as not found.
///
/// # Safety
/// `out` is null or points at a value of at least
/// `VALUE_OBJECT_OFFSET_WORDS + 2` words.
unsafe fn holds_object(out: *const u32) -> bool {
    !out.is_null()
        // SAFETY: a value of the caller's, readable as above.
        && unsafe {
            *out & VALUE_KIND_MASK == VALUE_OBJECT
                && out.add(VALUE_OBJECT_OFFSET_WORDS).cast::<usize>().read_unaligned() != 0
        }
}

/// In place of the UI runtime's `ApplicationDomain.getDefinition(name)`:
/// an icon class of the title's is looked up as the look picked now
/// ([`redirected`]); the title's own name when that lookup does not answer
/// with a class ([`holds_object`]), as for a movie we did not serve.
unsafe extern "system" fn class_lookup(vm: usize, domain: usize, out: *mut u32, name: *const u8, len: u32) {
    // SAFETY: the function as it was, same signature.
    let original: ClassLookup = unsafe { std::mem::transmute(CLASS_LOOKUP.load(Ordering::Acquire)) };
    let asked = (!out.is_null() && !name.is_null() && len > 0 && len <= 256)
        // SAFETY: the caller's string data, `len` bytes long, alive for the call.
        .then(|| unsafe { std::slice::from_raw_parts(name, len as usize) });
    if let Some(alternate) = asked.and_then(redirected) {
        // SAFETY: the title's arguments, with a name of ours that lives as
        // long as the process.
        unsafe { original(vm, domain, out, alternate.as_ptr(), alternate.len() as u32) };
        // SAFETY: `out` is not null, and the lookup has just written its
        // answer value there.
        if unsafe { holds_object(out) } {
            return;
        }
    }
    // SAFETY: the title's own call.
    unsafe { original(vm, domain, out, name, len) }
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::Mutex;

    use std::sync::atomic::{AtomicU8, Ordering};

    use super::super::playstation::tests::title_like;
    use super::super::{ICON_CLASS, LIVE_PLATFORM, LOOK_MARKERS, LOOK_PROBE, Style, icon_class};
    use super::{
        CLASS_LOOKUP, InMemory, LARGEST_MOVIE_BYTES, LIVE_ICONS, Location, MOST_MADE, Request,
        TEXT_BUFFER_BYTES, TITLE, Title, UiString, UiText, VALUE_OBJECT, VALUE_OBJECT_OFFSET_WORDS,
        address_text, class_lookup, holds_object, kept, movie_address, redirected,
    };

    /// A UI runtime string block: twelve bytes of header, then the text and
    /// its NUL, in words so that it is aligned like the title's.
    fn block(text: &[u8]) -> Vec<u64> {
        let mut bytes = vec![0u8; 12];
        bytes.extend(text);
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let (words, _) = bytes.as_chunks::<8>();
        words.iter().map(|word| u64::from_le_bytes(*word)).collect()
    }

    fn string(block: &[u64]) -> UiString {
        UiString(block.as_ptr().addr())
    }

    #[test]
    fn an_address_in_memory_gives_its_address_length_and_tag() {
        assert_eq!(
            InMemory::parse("memory:$00000000DEADBEEF,300,0:tag-one"),
            Some(InMemory {
                address: 0xDEAD_BEEF,
                len: 300,
                tag: "tag-one",
            })
        );
    }

    #[test]
    fn other_addresses_are_not_in_memory() {
        for text in [
            "disk:/our/movie",
            "memory:$0000000000000000,10,0:tag",
            "memory:$00000000DEADBEEF,0,0:tag",
            "memory:$00000000DEADBEEF,7,0:tag",
            "memory:$00000000DEADBEEF,ten,0:tag",
            "memory:$00000000DEADBEEF,10,0",
            "memory:$XYZ,10,0:tag",
        ] {
            assert_eq!(InMemory::parse(text), None, "{text}");
        }
        let too_large = format!("memory:$00000000DEADBEEF,{},0:tag", LARGEST_MOVIE_BYTES + 1);
        assert_eq!(InMemory::parse(&too_large), None);
        assert!(InMemory::parse("memory:$00000000DEADBEEF,8,0:tag").is_some());
    }

    #[test]
    fn our_address_text_parses_back_to_our_movie() {
        let movie = [1u8; 9];

        let text = address_text(&movie, "our.movie").unwrap();

        assert_eq!(
            InMemory::parse(text.to_str().unwrap()),
            Some(InMemory {
                address: movie.as_ptr().addr(),
                len: 9,
                tag: "darner:our.movie",
            })
        );
    }

    #[test]
    fn a_string_gives_its_text_whatever_its_flag_bits() {
        let block = block(b"memory:$1,2,0:tag");

        // SAFETY: the block is ours and ends in a NUL.
        let read = unsafe { UiText::read(UiString(block.as_ptr().addr() | 2)) };

        assert_eq!(read.as_ref().map(UiText::as_str), Some("memory:$1,2,0:tag"));
    }

    #[test]
    fn a_null_an_empty_an_overlong_or_a_wrapping_string_gives_nothing() {
        let empty = block(b"");
        let longest = block(&[b'a'; TEXT_BUFFER_BYTES - 1]);
        let overlong = block(&[b'a'; TEXT_BUFFER_BYTES]);

        // SAFETY: a null string and one whose text would start past the end
        // of the address space are not read; the blocks are ours, end in a
        // NUL and are read no further than it.
        let read = unsafe {
            [
                UiText::read(UiString(1)).is_some(),
                UiText::read(UiString(usize::MAX)).is_some(),
                UiText::read(string(&empty)).is_some(),
                UiText::read(string(&longest)).is_some(),
                UiText::read(string(&overlong)).is_some(),
            ]
        };

        assert_eq!(read, [false, false, false, true, false]);
    }

    #[test]
    fn only_two_kinds_of_request_are_acted_on() {
        assert_eq!(Request::try_from(0), Ok(Request::HandedOver));
        assert_eq!(Request::try_from(3), Ok(Request::LoadedByAMovie));
        for kind in [1, 2, 4, u32::MAX] {
            assert_eq!(Request::try_from(kind), Err(kind));
        }
    }

    /// A stand-in for the title's function: the answer is the string its
    /// first argument names.
    unsafe extern "system" fn build_address(
        this: *mut c_void,
        out: *mut UiString,
        _: *const Location,
    ) {
        // SAFETY: the test passes a live answer slot.
        unsafe { out.write(UiString(this.addr())) };
    }

    static ASSIGNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    /// A stand-in for the title's string assignment: it records the text.
    unsafe extern "system" fn assign_string(_: *mut UiString, text: *const c_char) {
        // SAFETY: the hook passes NUL-terminated text.
        let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned();
        ASSIGNED.lock().unwrap().push(text);
    }

    /// Asks the hook as the UI runtime would: `kind` of request, the name
    /// `name` names, and the store's answer `answer` names. Returns the
    /// texts the hook assigned.
    fn ask(kind: u32, name: &[u64], answer: &[u64]) -> Vec<String> {
        let location = Location {
            kind,
            name: string(name),
        };
        let mut out = UiString(0);
        movie_address(
            answer.as_ptr().cast_mut().cast(),
            &raw mut out,
            &raw const location,
        );
        assert_eq!(out.0, answer.as_ptr().addr());
        std::mem::take(&mut *ASSIGNED.lock().unwrap())
    }

    fn in_memory(movie: &[u8], tag: &str) -> Vec<u64> {
        block(
            format!(
                "memory:${:016X},{},0:{tag}",
                movie.as_ptr().addr(),
                movie.len()
            )
            .as_bytes(),
        )
    }

    /// What the test's pick gives: 0 the title's own, 1 key caps, 2
    /// PlayStation symbols.
    static WANTED: AtomicU8 = AtomicU8::new(1);

    fn want(style: Option<Style>) {
        let code = match style {
            None => 0,
            Some(Style::KeyCaps) => 1,
            Some(Style::PlayStation) => 2,
        };
        WANTED.store(code, Ordering::Relaxed);
    }

    #[test]
    fn a_movie_loaded_by_name_is_answered_with_the_redrawn_copy_of_what_the_store_holds() {
        let title = Title {
            build_address,
            assign_string,
            styles: vec![Style::KeyCaps, Style::PlayStation],
            pick: Box::new(|| match WANTED.load(Ordering::Relaxed) {
                1 => Some(Style::KeyCaps),
                2 => Some(Style::PlayStation),
                _ => None,
            }),
        };
        assert!(TITLE.set(title).is_ok());
        let name = block(b"our.movie");
        // Drawn like the title's, so that both styles can redraw it.
        let icons = title_like();
        let again = icons.clone();
        let other = [&b"GFX\x0b"[..], &13u32.to_le_bytes(), &[0; 5]].concat();
        let (one, two) = (in_memory(&icons, "tag-one"), in_memory(&again, "tag-two"));

        // Nothing is kept yet: the title's answer stands.
        assert_eq!(ask(3, &name, &one), [""; 0]);

        assert_eq!(ask(0, &name, &one), [""; 0]);
        let served = ask(3, &name, &one);
        assert_eq!(served.len(), 1);
        let ours = InMemory::parse(&served[0]).unwrap();
        assert_eq!(ours.tag, "darner:our.movie");
        assert_ne!(ours.address, icons.as_ptr().addr());
        // Only a movie loaded by a movie is answered with the copy.
        assert_eq!(ask(2, &name, &one), [""; 0]);

        // The same movie under another tag shares the copy.
        assert_eq!(ask(0, &name, &two), [""; 0]);
        assert_eq!(ask(3, &name, &two), served);

        // The tag at another address is not the movie the copy was made of.
        let moved = in_memory(&again, "tag-one");
        assert_eq!(ask(3, &name, &moved), [""; 0]);

        // Another movie handed over under the tag ends the copy's use there.
        let replaced = in_memory(&other, "tag-one");
        assert_eq!(ask(0, &name, &replaced), [""; 0]);
        assert_eq!(ask(3, &name, &one), [""; 0]);
        assert_eq!(ask(3, &name, &two), served);

        // The style is picked again on every load: the last device used
        // changes what the next load shows.
        want(Some(Style::PlayStation));
        let symbols = ask(3, &name, &two);
        assert_eq!(symbols.len(), 1);
        assert_ne!(symbols, served);
        assert_eq!(InMemory::parse(&symbols[0]).unwrap().tag, "darner:our.movie");
        // The title's own Xbox pictures are served as our copy too, so that
        // it carries every look's alternate classes.
        want(None);
        let xbox = ask(3, &name, &two);
        assert_eq!(xbox.len(), 1);
        assert_ne!(xbox, served);
        assert_ne!(xbox, symbols);
        want(Some(Style::KeyCaps));
        assert_eq!(ask(3, &name, &two), served);
        want(Some(Style::PlayStation));
        assert_eq!(ask(3, &name, &two), symbols, "each style is drawn once");

        // Every served copy exports each look's icons, and an icon's class
        // is looked up as its live class, which shows the look picked now:
        // the probe the live icons ask each frame names that look's marker.
        let live_icons = LIVE_ICONS.load(Ordering::Relaxed);
        assert_ne!(live_icons, 0);
        let number = live_icons.trailing_zeros();
        let class = [ICON_CLASS, number.to_string().as_bytes()].concat();
        let live = icon_class(LIVE_PLATFORM, number);
        assert_eq!(redirected(&class).map(<[u8]>::to_vec), Some(live));
        want(Some(Style::PlayStation));
        assert_eq!(redirected(LOOK_PROBE), Some(LOOK_MARKERS[2]));
        want(Some(Style::KeyCaps));
        assert_eq!(redirected(LOOK_PROBE), Some(LOOK_MARKERS[1]));
        want(None);
        assert_eq!(redirected(LOOK_PROBE), Some(LOOK_MARKERS[0]));
        // Other classes, and icons no copy exports, are looked up as asked.
        assert_eq!(redirected(b"platform_xbsx.input_icons.Main"), None);
        assert_eq!(redirected(b"rockstar.input_icons.InputIconV2"), None);
        let missing = live_icons.trailing_ones();
        assert_eq!(redirected(&[ICON_CLASS, missing.to_string().as_bytes()].concat()), None);

        // However many different icon movies come, only so many are kept, and
        // the ones kept are still served.
        for extra in 1..MOST_MADE + 3 {
            let mut movie = icons.clone();
            movie.resize(icons.len() + extra, 0);
            let len = u32::try_from(movie.len()).unwrap().to_le_bytes();
            movie[4..8].copy_from_slice(&len);
            let stored = in_memory(&movie, "tag-more");
            assert_eq!(ask(0, &name, &stored), [""; 0]);
            let answered = ask(3, &name, &stored).len();
            assert_eq!(answered, usize::from(extra < MOST_MADE), "movie {extra}");
        }
        assert_eq!(kept().made.len(), MOST_MADE);
        assert_eq!(ask(3, &name, &two), xbox);
    }

    /// What the stand-in lookup answers for a name of ours.
    static ALTERNATE_ANSWER: AtomicU8 = AtomicU8::new(0);
    /// The names the stand-in lookup was asked, in order.
    static ASKED: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
    /// The object the stand-in answers for the title's own name.
    const TITLES_CLASS: usize = 0x7171;
    /// The object it answers for a name of ours that is found.
    const OUR_CLASS: usize = 0x0042;

    /// A value as the lookup writes it: its kind in the first word, an
    /// object's pointer at `VALUE_OBJECT_OFFSET_WORDS`.
    fn value(kind: u32, object: usize) -> [u32; 8] {
        let mut words = [0u32; 8];
        words[0] = kind;
        let pointer = object.to_le_bytes();
        for (word, bytes) in words[VALUE_OBJECT_OFFSET_WORDS..].iter_mut().zip(pointer.chunks(4)) {
            *word = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        words
    }

    /// Stands in for the title's lookup: the title's own names are found;
    /// a name of ours gets [`ALTERNATE_ANSWER`] (0 found, 1 a null object,
    /// 2 a value of another kind).
    unsafe extern "system" fn stand_in(_vm: usize, _domain: usize, out: *mut u32, name: *const u8, len: u32) {
        // SAFETY: the name the hook passes, `len` bytes long.
        let name = unsafe { std::slice::from_raw_parts(name, len as usize) }.to_vec();
        let ours = LOOK_MARKERS.contains(&&*name);
        ASKED.lock().unwrap().push(name);
        let answer = match (ours, ALTERNATE_ANSWER.load(Ordering::Relaxed)) {
            (false, _) => value(VALUE_OBJECT, TITLES_CLASS),
            (true, 0) => value(VALUE_OBJECT, OUR_CLASS),
            (true, 1) => value(VALUE_OBJECT, 0),
            (true, _) => value(0, 0),
        };
        // SAFETY: the test's answer buffer, as long as `answer`.
        unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), out, answer.len()) };
    }

    #[test]
    fn a_lookup_of_ours_that_finds_no_class_falls_back_to_the_titles_name() {
        CLASS_LOOKUP.store(stand_in as *const () as usize, Ordering::Release);
        // The live icons' probe is always looked up as a name of ours.
        let asked = LOOK_PROBE;
        let object = |out: &[u32; 8]| {
            let mut pointer = [0u8; 8];
            for (bytes, word) in pointer.chunks_mut(4).zip(&out[VALUE_OBJECT_OFFSET_WORDS..]) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            usize::from_le_bytes(pointer)
        };
        for (answer, expected, calls) in [(0, OUR_CLASS, 1), (1, TITLES_CLASS, 2), (2, TITLES_CLASS, 2)] {
            ALTERNATE_ANSWER.store(answer, Ordering::Relaxed);
            ASKED.lock().unwrap().clear();
            let mut out = [0u32; 8];
            // SAFETY: a value buffer of eight words and a name of `asked.len()` bytes.
            unsafe { class_lookup(0, 0, out.as_mut_ptr(), asked.as_ptr(), asked.len() as u32) };
            let names = ASKED.lock().unwrap().clone();
            assert_eq!(names.len(), calls, "answer {answer}: {names:?}");
            assert!(LOOK_MARKERS.contains(&&*names[0]), "ours is asked first");
            if calls == 2 {
                assert_eq!(names[1], asked, "then the title's own name");
            }
            assert_eq!(object(&out), expected, "answer {answer}");
        }
    }

    #[test]
    fn only_an_object_with_a_pointer_counts_as_a_found_class() {
        // SAFETY: null, or values of eight words.
        unsafe {
            assert!(!holds_object(std::ptr::null()));
            assert!(holds_object(value(VALUE_OBJECT, OUR_CLASS).as_ptr()));
            assert!(!holds_object(value(VALUE_OBJECT, 0).as_ptr()));
            assert!(!holds_object(value(0, OUR_CLASS).as_ptr()));
            assert!(!holds_object(value(VALUE_OBJECT | 0x20, 0).as_ptr()));
        }
    }
}
