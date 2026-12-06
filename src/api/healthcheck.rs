//! Dependency-free HTTP readiness probe used by the container `HEALTHCHECK`.
//!
//! The runtime image ships no curl or wget, so `dcgaimodel healthcheck` performs a plain
//! HTTP/1.1 GET with the standard library only and reports whether the server answered 200.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Readiness URL probed when `dcgaimodel healthcheck` is run without `--url`.
pub const DEFAULT_HEALTHCHECK_URL: &str = "http://127.0.0.1:8080/health/ready";

/// Total time budget for one probe: connect, send and read the status line.
pub const DEFAULT_HEALTHCHECK_TIMEOUT: Duration = Duration::from_secs(3);

/// Sends `GET <url>` and returns the HTTP status code, or an error describing why no status
/// line was received within `timeout`. Only `http://host[:port][/path]` URLs are supported.
pub fn probe_http_status(url: &str, timeout: Duration) -> Result<u16, String> {
    let deadline = Instant::now() + timeout;
    let target = HttpTarget::parse(url)?;
    let addresses: Vec<SocketAddr> = (target.host.as_str(), target.port)
        .to_socket_addrs()
        .map_err(|error| format!("could not resolve {}: {error}", target.host))?
        .collect();
    if addresses.is_empty() {
        return Err(format!("{} resolved to no addresses", target.host));
    }

    let mut last_error = String::new();
    let mut stream = None;
    for address in addresses {
        match TcpStream::connect_timeout(&address, remaining(deadline)?) {
            Ok(connected) => {
                stream = Some(connected);
                break;
            }
            Err(error) => last_error = format!("could not connect to {address}: {error}"),
        }
    }
    let mut stream = stream.ok_or(last_error)?;

    stream
        .set_write_timeout(Some(remaining(deadline)?))
        .map_err(|error| error.to_string())?;
    let request = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: dcgaimodel-healthcheck\r\nAccept: */*\r\nConnection: close\r\n\r\n",
        target.path, target.host_header
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("could not send request: {error}"))?;

    let mut response = Vec::with_capacity(256);
    let mut buffer = [0_u8; 256];
    loop {
        if let Some(line_end) = response.windows(2).position(|pair| pair == b"\r\n") {
            return parse_status_line(&response[..line_end]);
        }
        if response.len() > 8 * 1024 {
            return Err("status line longer than 8 KiB".to_owned());
        }
        stream
            .set_read_timeout(Some(remaining(deadline)?))
            .map_err(|error| error.to_string())?;
        match stream.read(&mut buffer) {
            Ok(0) => {
                return Err("connection closed before a status line was received".to_owned());
            }
            Ok(read) => response.extend_from_slice(&buffer[..read]),
            Err(error) => return Err(format!("could not read response: {error}")),
        }
    }
}

/// Runs the probe and maps it to a process exit code: 0 for HTTP 200, 1 for anything else.
pub fn healthcheck_exit_code(url: &str, timeout: Duration) -> i32 {
    match probe_http_status(url, timeout) {
        Ok(200) => 0,
        Ok(status) => {
            eprintln!("healthcheck: {url} returned HTTP {status}");
            1
        }
        Err(error) => {
            eprintln!("healthcheck: {url}: {error}");
            1
        }
    }
}

fn remaining(deadline: Instant) -> Result<Duration, String> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        Err("timed out".to_owned())
    } else {
        Ok(left)
    }
}

fn parse_status_line(line: &[u8]) -> Result<u16, String> {
    let line = std::str::from_utf8(line).map_err(|_| "status line is not UTF-8".to_owned())?;
    let mut parts = line.split(' ');
    let version = parts.next().unwrap_or_default();
    if !version.starts_with("HTTP/1.") {
        return Err(format!("unexpected status line `{line}`"));
    }
    parts
        .next()
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| format!("unexpected status line `{line}`"))
}

#[derive(Debug, PartialEq, Eq)]
struct HttpTarget {
    host: String,
    host_header: String,
    port: u16,
    path: String,
}

impl HttpTarget {
    fn parse(url: &str) -> Result<Self, String> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| format!("only http:// URLs are supported, got `{url}`"))?;
        let (authority, path) = match rest.find('/') {
            Some(index) => (&rest[..index], &rest[index..]),
            None => (rest, "/"),
        };
        if authority.is_empty() || authority.contains('@') {
            return Err(format!("invalid host in `{url}`"));
        }
        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let (host, after) = bracketed
                .split_once(']')
                .ok_or_else(|| format!("invalid IPv6 host in `{url}`"))?;
            let port = match after.strip_prefix(':') {
                Some(port) => parse_port(port, url)?,
                None if after.is_empty() => 80,
                None => return Err(format!("invalid host in `{url}`")),
            };
            (host.to_owned(), port)
        } else {
            match authority.rsplit_once(':') {
                Some((host, port)) => (host.to_owned(), parse_port(port, url)?),
                None => (authority.to_owned(), 80),
            }
        };
        if host.is_empty() {
            return Err(format!("invalid host in `{url}`"));
        }
        Ok(Self {
            host,
            host_header: authority.to_owned(),
            port,
            path: path.to_owned(),
        })
    }
}

fn parse_port(port: &str, url: &str) -> Result<u16, String> {
    port.parse::<u16>()
        .map_err(|_| format!("invalid port in `{url}`"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    /// Accepts one connection, reads the request head, answers with `response` and returns
    /// the request it received.
    fn one_shot_server(response: &'static str) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 512];
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let read = stream.read(&mut buffer).unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
            }
            stream.write_all(response.as_bytes()).unwrap();
            String::from_utf8(request).unwrap()
        });
        (format!("http://{address}/health/ready"), handle)
    }

    #[test]
    fn healthy_server_returns_exit_code_zero_and_sends_plain_get() {
        let (url, server) = one_shot_server(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}",
        );
        assert_eq!(healthcheck_exit_code(&url, Duration::from_secs(3)), 0);
        let request = server.join().unwrap();
        assert!(
            request.starts_with("GET /health/ready HTTP/1.1\r\n"),
            "{request}"
        );
        assert!(request.contains("\r\nHost: 127.0.0.1:"), "{request}");
    }

    #[test]
    fn non_200_status_returns_exit_code_one() {
        let (url, server) =
            one_shot_server("HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n");
        assert_eq!(probe_http_status(&url, Duration::from_secs(3)), Ok(503));
        server.join().unwrap();

        let (url, server) =
            one_shot_server("HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n");
        assert_eq!(healthcheck_exit_code(&url, Duration::from_secs(3)), 1);
        server.join().unwrap();
    }

    #[test]
    fn closed_port_returns_exit_code_one() {
        let address = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap()
        };
        let url = format!("http://{address}/health/ready");
        assert_eq!(healthcheck_exit_code(&url, Duration::from_secs(3)), 1);
    }

    #[test]
    fn silent_server_times_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/health/ready", listener.local_addr().unwrap());
        let started = Instant::now();
        let result = probe_http_status(&url, Duration::from_millis(300));
        assert!(result.is_err(), "{result:?}");
        assert!(started.elapsed() < Duration::from_secs(3));
        drop(listener);
    }

    #[test]
    fn garbage_response_is_unhealthy() {
        let (url, server) = one_shot_server("not http at all\r\n\r\n");
        assert_eq!(healthcheck_exit_code(&url, Duration::from_secs(3)), 1);
        server.join().unwrap();
    }

    #[test]
    fn parses_supported_urls_and_rejects_others() {
        assert_eq!(
            HttpTarget::parse(DEFAULT_HEALTHCHECK_URL).unwrap(),
            HttpTarget {
                host: "127.0.0.1".to_owned(),
                host_header: "127.0.0.1:8080".to_owned(),
                port: 8080,
                path: "/health/ready".to_owned(),
            }
        );
        let ipv6 = HttpTarget::parse("http://[::1]:9000").unwrap();
        assert_eq!(
            (ipv6.host.as_str(), ipv6.port, ipv6.path.as_str()),
            ("::1", 9000, "/")
        );
        assert_eq!(HttpTarget::parse("http://localhost/x").unwrap().port, 80);
        assert!(HttpTarget::parse("https://127.0.0.1/health/ready").is_err());
        assert!(HttpTarget::parse("http://127.0.0.1:notaport/").is_err());
        assert!(HttpTarget::parse("http:///health").is_err());
    }
}
