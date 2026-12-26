'use client';

import { useRef, useState, type ReactNode } from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { LoaderCircle, Play, X } from 'lucide-react';
import styles from './sdo.module.css';

type SolarImage = { channel: string; version: string };
const channels = ['094', '131', '171', '193', '211', '304', '335', '1600', '1700'];
const small = [256, 512];
const large = [1024, 2048, 4096];
// NASA replaces the images about every 15 minutes.
const REFRESH_MS = 5 * 60_000;
const nasaCode = (image: SolarImage) => image.channel.padStart(4, '0');
// NASA replaces these files in place; the version makes an open page load the new ones.
const nasaImage = (image: SolarImage, size: number) =>
  `https://sdo.gsfc.nasa.gov/assets/img/latest/latest_${size}_${nasaCode(image)}.jpg?v=${encodeURIComponent(image.version)}`;

function Picture({ image, full = false, onUnavailable }: { image: SolarImage; full?: boolean; onUnavailable?: () => void }) {
  const [failed, setFailed] = useState(false);
  if (failed) return <span className={styles.missing}>Image unavailable</span>;
  const sizes = full ? large : small;
  const display = full ? '(max-aspect-ratio: 1/1) calc(100vw - 24px), calc(100dvh - 80px)' : '(max-width: 1000px) 96px, 140px';
  return <picture className={styles.picture}>
    <img src={nasaImage(image, sizes[0])} srcSet={sizes.map(size => `${nasaImage(image, size)} ${size}w`).join(', ')} sizes={display}
      width={full ? 4096 : 256} height={full ? 4096 : 256} decoding="async"
      alt={`Sun in SDO AIA ${image.channel} Å`} onError={() => { setFailed(true); onUnavailable?.(); }} />
  </picture>;
}

function Movie({ image }: { image: SolarImage }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const started = useRef(false);
  const [loading, setLoading] = useState(true);
  const [hasPlayed, setHasPlayed] = useState(false);
  const [needsPlay, setNeedsPlay] = useState(false);
  const [videoError, setVideoError] = useState(false);
  const code = nasaCode(image);
  const fail = () => { setVideoError(true); setLoading(false); setNeedsPlay(false); };
  const play = async (video: HTMLVideoElement) => {
    started.current = true;
    setNeedsPlay(false);
    setLoading(true);
    try {
      await video.play();
    } catch (error) {
      if (!video.isConnected || (error instanceof DOMException && error.name === 'AbortError')) return;
      setLoading(false);
      setNeedsPlay(true);
    }
  };
  return <div className={styles.movie} aria-busy={loading}>
    <video ref={videoRef} className={loading && !hasPlayed ? styles.loadingVideo : undefined} controls={!loading || hasPlayed} muted loop playsInline preload="auto" onError={fail}
      onCanPlay={event => { if (!started.current) void play(event.currentTarget); }}
      onPlaying={() => { started.current = true; setHasPlayed(true); setLoading(false); setNeedsPlay(false); }}
      onWaiting={() => setLoading(true)}
      onPause={() => setLoading(false)}
      poster={nasaImage(image, 1024)} aria-label={`SDO AIA ${image.channel} Å: latest 48 hours`}>
      <source src={`https://sdo.gsfc.nasa.gov/assets/img/latest/mpeg/latest_1024_${code}.mp4`} type="video/mp4" onError={fail} />
    </video>
    {loading && !hasPlayed && <div className={styles.movieStatus} role="status"><LoaderCircle className={styles.spinner} size={24} aria-hidden="true" />Loading video…</div>}
    {needsPlay && !videoError && <div className={styles.movieStatus}><button className={styles.resume} onClick={() => { if (videoRef.current) void play(videoRef.current); }}><Play size={18} aria-hidden="true" />Play video</button></div>}
    {videoError && <p role="alert">Video unavailable. <a href={`https://sdo.gsfc.nasa.gov/data/latest48.php?q=${code}`} target="_blank" rel="noreferrer">Open on NASA</a></p>}
  </div>;
}

function Viewer({ image }: { image: SolarImage }) {
  const [playing, setPlaying] = useState(false);
  return <>
    <div className={styles.viewerHeader}>
      <div><Dialog.Title>SDO · AIA {image.channel} Å</Dialog.Title>
        <Dialog.Description>NASA / SDO{playing ? ' · Live 48-hour movie from NASA' : ''}</Dialog.Description></div>
      <div className={styles.actions}>
        <button onClick={() => setPlaying(value => !value)}>{playing ? 'Image' : <><Play size={14} aria-hidden="true" />Play 48h</>}</button>
        <Dialog.Close className={styles.close} aria-label="Close SDO viewer"><X size={20} aria-hidden="true" /></Dialog.Close>
      </div>
    </div>
    <div className={styles.viewerBody}>
      {playing ? <Movie image={image} /> : <Picture key={image.channel} image={image} full />}
    </div>
  </>;
}

export type SunViewer = {
  /** Undefined until the browser's clock is known. */
  version: string | undefined;
  open: (channel: string, opener: HTMLButtonElement) => void;
  dialog: ReactNode;
};

/** The full-screen viewer that every Sun image on a page opens. Images keep their version while it is open. */
export function useSunViewer(now: number | undefined): SunViewer {
  const [selected, setSelected] = useState<string | null>(null);
  const [version, setVersion] = useState<string>();
  const opener = useRef<HTMLButtonElement | null>(null);
  const latest = now === undefined ? undefined : new Date(Math.floor(now / REFRESH_MS) * REFRESH_MS).toISOString();
  if (selected === null && version !== latest) setVersion(latest);
  const open = (channel: string, button: HTMLButtonElement) => { opener.current = button; setSelected(channel); };
  const dialog = <Dialog.Root open={selected !== null} onOpenChange={isOpen => { if (!isOpen) setSelected(null); }}>
      <Dialog.Portal><Dialog.Overlay className={styles.overlay} />
        <Dialog.Content className={styles.viewer} onKeyDown={event => {
          if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.currentTarget.querySelector('video')) return;
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
          event.preventDefault();
          const direction = event.key === 'ArrowLeft' ? -1 : 1;
          setSelected(current => {
            if (!current) return current;
            return channels[(channels.indexOf(current) + direction + channels.length) % channels.length];
          });
        }} onCloseAutoFocus={event => {
          event.preventDefault();
          opener.current?.focus();
        }}>
          {selected && version && <Viewer image={{ channel: selected, version }} />}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>;
  return { version, open, dialog };
}

/** The Sun as it looks now, in the wavelength that shows the corona best. Leaves the page when NASA's image fails. */
export function SunCard({ viewer }: { viewer: SunViewer }) {
  const [failedVersion, setFailedVersion] = useState<string>();
  const { version } = viewer;
  if (version && version === failedVersion) return null;
  const image = version && { channel: '171', version };
  return <button type="button" className={styles.sun} disabled={!version} onClick={event => viewer.open('171', event.currentTarget)}>
    {/* eslint-disable-next-line @next/next/no-img-element */}
    {image && <img src={nasaImage(image, 512)} srcSet={[512, 1024].map(size => `${nasaImage(image, size)} ${size}w`).join(', ')} sizes="(max-width: 900px) 100vw, 500px"
      alt="" decoding="async" onError={() => setFailedVersion(version)} />}
    <span><strong>The Sun today</strong> NASA SDO, 171 Å</span>
  </button>;
}

export default function SDOChannels({ viewer: { version, open } }: { viewer: SunViewer }) {
  const [failedVersion, setFailedVersion] = useState<string>();
  if (!version || version === failedVersion) return null;
  return <section className={styles.section} aria-label="SDO AIA">
    <h2>The Sun in nine wavelengths</h2>
    <div className={styles.strip} role="group" aria-label="SDO AIA channels">
      {channels.map(channel => <button key={channel} className={styles.channel} aria-label={`Open AIA ${channel} Å`}
        onClick={event => open(channel, event.currentTarget)}>
        <span className={styles.thumbnail}><Picture key={version} image={{ channel, version }} onUnavailable={() => setFailedVersion(version)} />
          <span className={styles.channelName} aria-hidden="true">{channel} Å</span>
        </span>
      </button>)}
    </div>
  </section>;
}
